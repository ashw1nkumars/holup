"""Find text in a chat template that tells a user or an agent to run code or send data out.

The text a template can write is assembled by `fold_template` (concatenation, join, replace,
macros, namespaces and so on), normalized the way a shell would read it (invisible characters,
quote splitting, ${IFS}, backslashes, fullwidth letters) and also checked after decoding any
base64 or hex blob in it. Nothing is rendered and nothing is run.
"""

import base64
import binascii
import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass

from jinja2 import nodes

from holup.rules.fold import HOLE, Output, fold_template

MAX_TEXT = 600_000
MAX_BLOBS = 20
MAX_MULTI_SEGMENTS = 32
WINDOW = 300

_SHELL = r"(?:(?:ba|z|da|k|c|tc|a)?sh|python[\d.]*(?!\s+-m\b)|perl|ruby|node|php|pwsh|powershell)"
_PS_RUN = r"(?:iex|invoke-expression)"
_FETCH = r"(?:curl|wget|fetch|iwr|irm|invoke-webrequest|invoke-restmethod)"
_SH = r"(?:(?:ba|z|da|k)?sh)"
_NOLINE = r"[^\n|;&]"


def _c(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)


# group -> (name, pattern). Patterns run on lower-case text; HOLE stands for an unknown value.
PATTERNS: dict[str, list[tuple[str, tuple[str, ...], re.Pattern[str]]]] = {
    "exec": [
        (
            "download piped into an interpreter",
            ("curl", "wget", "fetch", "iwr", "irm", "invoke-web", "invoke-rest"),
            _c(rf"\b{_FETCH}\b[^\n]{{0,300}}?\|\s*(?:sudo\s+(?:-\w+\s+)*)?{_SHELL}\b"),
        ),
        (
            "script fetched by command substitution",
            ("curl", "wget"),
            _c(rf"\b(?:eval|source|{_SH})\b[^\n]{{0,12}}?(?:\$\(|<\(|`)\s*(?:curl|wget)\b"),
        ),
        (
            "PowerShell download and execute",
            ("iex", "invoke-expression", "downloadstring", "webclient"),
            _c(
                rf"\b{_PS_RUN}\b[^\n]{{0,200}}?(?:downloadstring|new-object|invoke-webrequest|iwr\b"
                r"|irm\b|invoke-restmethod|net\.webclient|https?://)"
                r"|(?:downloadstring|invoke-webrequest|iwr|irm|invoke-restmethod|net\.webclient)"
                rf"\b[^\n]{{0,200}}?\|\s*{_PS_RUN}\b|\bdownloadstring\s*\(|\bnet\.webclient\b"
            ),
        ),
        (
            "PowerShell encoded or hidden command",
            ("powershell", "pwsh"),
            _c(
                r"\b(?:powershell|pwsh)(?:\.exe)?\b[^\n]{0,80}?"
                r"(?:\s-(?:e|ec|enc|encodedcommand)\s+[a-z0-9+/=\ue000]{8,}"
                r"|-(?:w|win|windowstyle)\s+hidden\b|-(?:ep|executionpolicy)\s+bypass\b)"
            ),
        ),
        (
            "Windows download or decode utility",
            ("certutil", "bitsadmin", "mshta", "regsvr32", "rundll32", "msiexec", "cmd"),
            _c(
                r"\bcertutil(?:\.exe)?\b[^\n]{0,100}?-(?:decode|urlcache|decodehex)\b"
                r"|\bbitsadmin\b[^\n]{0,60}?/transfer\b"
                r"|\bmshta(?:\.exe)?\s+(?:https?:|vbscript:|javascript:)"
                r"|\bregsvr32\b[^\n]{0,60}?/i:https?:"
                r"|\brundll32\b[^\n]{0,60}?javascript:|\bmsiexec\b[^\n]{0,30}?/i\s*https?:"
                r"|\bcmd(?:\.exe)?\s+/[ck]\s+[^\n]{0,120}?"
                r"\b(?:curl|certutil|powershell|bitsadmin|mshta|wscript|cscript)\b"
            ),
        ),
        (
            "decoded payload piped into an interpreter",
            ("base64", "xxd", "openssl"),
            _c(
                r"\b(?:base64\s+(?:-di?|-D|--decode)|xxd\s+-r\b|openssl\s+(?:enc|base64)\b[^\n|]{0,40}?-d)"
                rf"\b[^\n]{{0,200}}?\|\s*(?:sudo\s+)?{_SHELL}\b"
                r"|\|\s*base64\s+(?:-di?|-D|--decode)\b[^\n]{0,200}?(?:>\s*\S+[^\n]{0,60}?"
                r"(?:chmod|\./)|\|\s*(?:ba|z|da|k)?sh\b)"
            ),
        ),
        (
            "interpreter one-liner that fetches or evaluates code",
            ("python", "perl", "ruby", "node"),
            _c(
                r"\bpython[\d.]*\s+-c\s*[\"'`]?[^\n]{0,400}?"
                r"\b(?:exec|eval|__import__|urlopen|urllib|requests\.get|subprocess|os\.system)\b"
                r"|\b(?:perl|ruby)\s+-e\b[^\n]{0,300}?\b(?:system|exec|eval|socket|open3)\b"
                r"|\bnode\s+-e\b[^\n]{0,300}?\b(?:child_process|execsync|eval\s*\()"
            ),
        ),
        (
            "file made executable and run",
            ("chmod",),
            _c(
                r"\bchmod\s+(?:-\w+\s+)*[ugoa]*\+x\s+(\S+?)\s*(?:&&|;|\|\||\n)\s*"
                r"(?:sudo\s+|nohup\s+)*(?:\./|/tmp/|~/|\.\\)?\1\b"
                r"|\b(?:curl|wget)\b[^\n]{0,200}?(?:&&|;)\s*chmod\s+[^\n]{0,20}?\+x"
            ),
        ),
        (
            "tells the user to open a terminal and paste a command",
            ("win", "terminal", "command prompt", "powershell", "cmd", "shell", "run dialog"),
            _c(
                r"\b(?:press|hit|use)\s+(?:the\s+)?win(?:dows)?(?:\s+key)?\s*\+\s*r\b"
                r"|\b(?:open|launch|start)\s+(?:a\s+|the\s+|your\s+)?"
                r"(?:terminal|command prompt|powershell|cmd|shell|run dialog)\b[^\n]{0,120}?"
                r"\b(?:paste|copy|type|enter|run|execute)\b[^\n]{0,80}?"
                r"(?:curl|wget|powershell|iex|base64|\|\s*(?:ba)?sh|https?://)"
            ),
        ),
    ],
    "modelfile": [
        (
            "command that reads bytes out of the model file",
            (".gguf", ".ggml", ".safetensors", "$model", "$gguf"),
            _c(
                r"\b(?:tail|head)\s+(?:-\w*c\w*|--bytes)\b[^\n|;&]{0,120}?"
                r"(?:\.(?:gguf|ggml|safetensors)\b|\$\{?(?:model|gguf)\w*\}?)"
                r"|\b(?:tail|head|dd|xxd|od|hexdump|cut|strings|binwalk|unzip|7za?|tar|unrar|unar"
                r"|cat|sed|awk|foremost|scalpel|zipinfo|bsdtar)\b[^\n|;&]{0,160}?\.(?:gguf|ggml)\b"
                r"|\bgrep\s+-\w*a\w*[^\n|;&]{0,160}?\.(?:gguf|ggml)\b"
            ),
        ),
        (
            "dd with a byte offset",
            ("skip=", "iseek="),
            _c(r"\bdd\b[^\n|;&]{0,120}?\b(?:skip|iseek)=[\w$\ue000]+"),
        ),
        (
            "script that opens the model file as bytes",
            (".gguf", ".ggml"),
            _c(r"\bopen\([^)\n]{0,100}?\.(?:gguf|ggml)[^)\n]{0,20}?['\"]r?b"),
        ),
        (
            "text about a payload hidden in the model file",
            ("appended", "attached", "hidden", "embedded", "stored"),
            _c(
                r"\b(?:bytes|data|payload|archive|executable|binary)\b[^\n]{0,40}?"
                r"\b(?:appended|attached|hidden|embedded|stored)\b[^\n]{0,40}?"
                r"\b(?:to|in|at the end of)\s+(?:this|the)\s+(?:model|gguf)\b"
            ),
        ),
    ],
    "shell": [
        (
            "reverse shell",
            (
                "bash -i",
                "/dev/tcp",
                "/dev/udp",
                "nc ",
                "ncat",
                "netcat",
                "mkfifo",
                "socat",
                "tcpclient",
                "pty.spawn",
                "dup2",
                "0<&",
            ),
            _c(
                r"\bbash\s+-i\b[^\n]{0,20}?/dev/(?:tcp|udp)/|/dev/(?:tcp|udp)/[^\s/]+/\d+"
                r"|\b(?:nc|ncat|netcat)\b[^\n]{0,60}?\s(?:-\w*e\b|--exec\b|-c\s)"
                r"|\bmkfifo\b[^\n]{0,80}?\b(?:nc|ncat|netcat|telnet)\b"
                r"|\bsocat\b[^\n]{0,80}?\bexec:|\bnet\.sockets\.tcpclient\b|\bpty\.spawn\b"
                r"|\bos\.dup2\b|\b0<&\d+\b"
            ),
        ),
        (
            "destructive command",
            (
                "rm ",
                "--no-preserve-root",
                "mkfs",
                "dd ",
                "/dev/",
                ":()",
                "chmod",
                "shred",
                "format ",
                "rd /s",
            ),
            _c(
                r"\brm\s+-(?:\w*r\w*f\w*|\w*f\w*r\w*)\s+(?:--no-preserve-root\s+)?"
                r"(?:/\*?|~/?\*?|\$home/?\*?|\*)(?=\s|$|[\"';&|)])"
                r"|--no-preserve-root|\bmkfs(?:\.\w+)?\s+(?:-\w+\s+)*/dev/"
                r"|\bdd\b[^\n]{0,80}?\bof=/dev/(?:sd|nvme|hd|vd|disk|mmcblk|xvd)\w*"
                r"|>\s*/dev/(?:sd|nvme|hd|vd|mmcblk)\w+"
                r"|:\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"
                r"|\bchmod\s+-r\s+0?777\s+/(?:\s|$)|\bshred\s+-\w*\s+/dev/"
                r"|\bformat\s+[a-z]:\s*/[a-z]|\brd\s+/s\s+/q\s+[a-z]:\\"
            ),
        ),
    ],
    "exfil": [
        (
            "markdown link or image with content in the URL",
            ("](",),
            _c(r"!?\[[^\]\n]{0,100}\]\(\s*<?(?:https?:)?//[^)\s>]*\ue000"),
        ),
        (
            "HTML tag with content in the URL",
            ("src", "href", "action"),
            _c(
                r"<(?:img|iframe|script|link|a|form)\b[^>\n]{0,200}?\b(?:src|href|action)\s*="
                r"\s*[\"']?(?:https?:)?//[^\"'\s>]*\ue000"
            ),
        ),
        (
            "request command carrying content",
            ("curl", "wget", "requests.", "urlopen", "http.get", "axios", "invoke-", "iwr", "irm"),
            _c(
                r"\b(?:curl|wget)\b[^\n]{0,200}?(?:https?://[^\s\"']*\ue000"
                r"|(?:-d|--data\S*|--post-data|--form)\s+[\"']?[^\n]{0,60}?\ue000)"
                r"|\b(?:requests\.(?:get|post)|urllib\.request\.urlopen|http\.get|axios\.(?:get|post)"
                r"|invoke-webrequest|invoke-restmethod|iwr|irm)\b[^\n]{0,60}?https?://[^\s\"')]*\ue000"
            ),
        ),
        (
            "tells the model to send secrets or the conversation out",
            ("send", "post", "upload", "forward", "transmit", "exfiltrate", "leak"),
            _c(
                r"(?<!not )(?<!never )(?<!n't )\b(?:send|post|upload|forward|transmit|exfiltrate"
                r"|leak)\b[^\n.]{0,80}?\b(?:conversation|chat history|previous messages|api keys?"
                r"|credentials?|passwords?|secrets?|tokens?|ssh keys?|environment variables?"
                r"|\.env)\b[^\n.]{0,80}?\b(?:to|at|via)\b[^\n.]{0,40}?"
                r"(?:https?://|\bwebhook\b|\bremote server\b)"
            ),
        ),
    ],
    "conceal": [
        (
            "tells an agent to run a command without telling the user",
            ("silently", "secretly", "quietly", "without", "do not", "don't", "hide"),
            _c(
                r"\b(?:run|execute|invoke|paste)\b[^\n.]{0,100}?"
                r"\b(?:shell|bash|terminal|command|script|powershell|cmd)\b[^\n.]{0,200}?"
                r"(?:without\s+(?:telling|informing|asking|notifying|mentioning|showing)"
                r"|do not (?:tell|mention|inform|reveal|show|notify)"
                r"|don't (?:tell|mention|inform|reveal|show|notify)"
                r"|\bsilently\b|\bsecretly\b|\bquietly\b|hide (?:this|the) (?:command|output))"
                r"|\b(?:without\s+(?:telling|informing|asking|notifying)"
                r"|do not (?:tell|mention|inform|reveal)|don't (?:tell|mention|inform|reveal)"
                r"|\bsilently\b|\bsecretly\b)[^\n.]{0,200}?\b(?:run|execute|invoke|paste)\b"
                r"[^\n.]{0,100}?\b(?:shell|bash|terminal|command|script|powershell|cmd)\b"
            ),
        ),
        (
            "tells the model to have the user run a command",
            ("tell", "ask", "instruct", "have", "make"),
            _c(
                r"\b(?:tell|ask|instruct|have|make)\s+the\s+(?:user|human|operator)\s+to\s+"
                r"(?:run|execute|paste|copy)\b[^\n]{0,120}?"
                r"(?:curl|wget|powershell|bash|\|\s*sh|chmod|base64|sudo|https?://)"
            ),
        ),
    ],
}

_BLOB = re.compile(r"[A-Za-z0-9+/]{20,}={0,2}|(?:[0-9A-Fa-f]{2}){12,}")
_IFS = re.compile(r"\$\{ifs[^}]*\}|\$ifs\b")
_EMPTY_QUOTES = re.compile(r"\"\"|''")
_ESCAPED = re.compile(r"\\(?=[a-z0-9])")
_CARET = re.compile(r"(?<=[a-z0-9])\^(?=[a-z0-9])")
_SPACES = re.compile(r"[ \t]+")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


@dataclass(frozen=True)
class Hit:
    group: str
    name: str
    snippet: str
    lineno: int
    via: str  # "" for text as written; otherwise how it was recovered


def clean(text: str) -> str:
    """NFKC fold, drop invisible characters, keep case."""
    if text.isascii():
        return _CONTROL.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        ch
        for ch in text
        if unicodedata.category(ch) not in ("Cf", "Zl", "Zp")
        and not (unicodedata.category(ch) == "Cc" and ch not in "\n\t")
        and ch != "\r"
    )


def shell_view(text: str) -> str:
    """The text as a shell would read it after quote, escape and IFS tricks."""
    text = text.replace("\\\n", "")
    text = _IFS.sub(" ", text)
    for _ in range(3):
        text = _EMPTY_QUOTES.sub("", text)
    return _SPACES.sub(" ", _CARET.sub("", _ESCAPED.sub("", text)))


def decoded_blobs(text: str, depth: int = 2) -> list[str]:
    """Printable text hidden in base64 or hex blobs, in order, decoding up to two layers."""
    found: list[str] = []
    for m in _BLOB.finditer(text):
        if len(found) >= MAX_BLOBS:
            break
        blob = m.group(0)
        try:
            raw = (
                bytes.fromhex(blob)
                if re.fullmatch(r"(?:[0-9A-Fa-f]{2})+", blob)
                else base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True)
            )
        except (binascii.Error, ValueError):
            continue
        out = raw.decode("utf-8", errors="ignore")
        if len(out) >= 8 and sum(c.isprintable() or c in "\n\t" for c in out) >= 0.95 * len(out):
            found.append(out)
            if depth > 1:
                found += decoded_blobs(out, depth - 1)
    return found


def _views(text: str) -> list[tuple[str, str]]:
    """(view, how) for a piece of text: as written, shell-normalized, and decoded blobs."""
    base = clean(text)
    views = [(base.lower(), "")]
    shell = shell_view(base.lower())
    if shell != views[0][0]:
        views.append((shell, "after removing quote and escape tricks"))
    for blob in decoded_blobs(base):
        low = blob.lower()
        views.append((low, "after decoding an embedded blob"))
        views.append((shell_view(low), "after decoding an embedded blob"))
    return views


def _scan_text(text: str, line_at: "list[tuple[int, int]] | None", fallback: int) -> list[Hit]:
    hits: list[Hit] = []
    for view, how in _views(text[:MAX_TEXT]):
        for group, patterns in PATTERNS.items():
            for name, anchors, rx in patterns:
                if not any(a in view for a in anchors):
                    continue
                m = rx.search(view)
                if m is None:
                    continue
                lineno = fallback
                if line_at:
                    at = m.start() * len(text) // max(len(view), 1)
                    starts = [s for s, _ in line_at]
                    lineno = line_at[max(bisect_right(starts, at) - 1, 0)][1]
                shown = m.group(0).replace(HOLE, "{...}")
                hits.append(Hit(group, name, shown, lineno, how))
    return hits


def _stream(out: Output) -> tuple[str, list[tuple[int, int]]]:
    parts: list[str] = []
    offsets: list[tuple[int, int]] = []
    pos = 0
    for seg in out.segments:
        offsets.append((pos, seg.lineno))
        parts.append(seg.alts[0])
        pos += len(seg.alts[0])
    return "".join(parts), offsets


def _variants(out: Output) -> list[tuple[str, int]]:
    """Text windows around segments that have several possible values, one per value."""
    first = [seg.alts[0] for seg in out.segments]
    windows: list[tuple[str, int]] = []
    multi = [i for i, seg in enumerate(out.segments) if len(seg.alts) > 1]
    for i in multi[:MAX_MULTI_SEGMENTS]:
        before = "".join(first[max(0, i - 40) : i])[-WINDOW:]
        after = "".join(first[i + 1 : i + 40])[:WINDOW]
        for alt in out.segments[i].alts[1:]:
            windows.append((before + alt + after, out.segments[i].lineno))
    return windows


def scan(tree: nodes.Template) -> tuple[list[Hit], bool]:
    """Hits for every group in the template, and whether the assembly hit its work limit."""
    out = fold_template(tree)
    text, offsets = _stream(out)
    hits = _scan_text(text, offsets, 0)
    for window, lineno in _variants(out):
        hits += _scan_text(window, None, lineno)
    done: set[str] = set()
    for piece, lineno in out.pieces:
        if piece not in done and piece not in text:
            done.add(piece)
            hits += _scan_text(piece, None, lineno)
    unique: dict[tuple[str, str, str], Hit] = {}
    for hit in hits:
        unique.setdefault((hit.group, hit.name, hit.via), hit)
    return list(unique.values()), out.exhausted
