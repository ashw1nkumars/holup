# What it does not do

The limits of the checks, so a clean result is read correctly.

- It does not look at what the weights mean, so it cannot find a backdoor in them or tell that a
  model was trained to misbehave. `--weights` only catches broken values (see
  [Weight checks](checks.md#weight-checks)).
- Chat-template and metadata checks are heuristics. They can flag harmless files (false
  positives) and miss deliberate evasions (false negatives). A clean result is not a statement
  that a file is safe.
- HU111 follows message content through the template: variables, set blocks, namespace
  attributes, loops, macro arguments and return values, filters and string methods (lower,
  strip, replace, split, join, slicing and similar), and sees it tested by `==`, `in`,
  `startswith`, `find` and friends, select tests and inline conditionals. It does not track
  the text a branch writes when that text is put in a variable and printed after the branch,
  content reached through a computed name (`message[key]`, `|attr`), or a test against a value
  that is not a string literal. It ignores control flow (a name that is tainted anywhere in its
  scope counts as tainted), stops refining after a fixed number of passes and a fixed amount of
  work on a hostile template, and reads the template without running it, so it cannot tell
  whether a branch is reachable.
- HU115 to HU119 read text, not intent. They fold string building the template does with
  constants, but a value that comes from the conversation, the date or any function holup does
  not model is unknown, so text whose letters are picked by such a value is missed. Also missed:
  more than two layers of base64, ciphers that need arithmetic holup does not model, and plain
  language instructions with no command in them ("download the updater and launch it as
  administrator"). The patterns are for common shells and tools (sh, PowerShell, certutil,
  python, perl); others are not covered. Text in a message at run time is not the template's
  and is out of scope. The evasion set lists each technique and each known gap.
- Big-endian files are detected but not parsed. GGUF version 1 is reported, not parsed.
- No detection rates are claimed, because none were measured. False positives on popular
  models were measured, and the results are in [the corpus page](corpus.md).

Treat the file as untrusted until you have a reason not to. holup reads it, it does not run it.

What comes next, and why, is in [the roadmap](roadmap.md).
