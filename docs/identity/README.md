# Identity reel

## v2 (current)

`v2/reel.svg` is the motion identity of holup: 9 scenes in 27.9 seconds, looping. It is drawn in
code (SVG and CSS, no video, no script), so GitHub plays it inline. `v2/reel.mp4` is the same reel
at 2560x1440 and 30 fps for sharing, and `v2/poster.png` is its closing frame. With reduced motion
turned on, the SVG shows the closing frame as a still.

Scenes:
1. Intro: HOL slams in on the desk, UP cuts in on paper, then O, L and P drop away so H and U close
   up into the mark, a GGUF file card (tiny-llama.gguf) slides in and a red stamp ring lands around HU.
2. A report card for fast-instruct.gguf, finding rows type on, the HOL UP stamp lands.
3. The first 24 bytes of tiny-llama.gguf: magic, version, tensor count, metadata count.
4. All 38 rules, lit group by group: structure, chat template, metadata.
5. The CLI scanning the two sample files.
6. tiny-llama.gguf gets the CLEARED stamp.
7. The three exit codes.
8. Spec sheet.
9. Outro: the report card is typed (name and tagline), the HU stamp lands on it, the URL types below.

Motion effects: the rule ids decode into place group by group, a highlighter sweeps under the two
critical findings, the 38 and the 960 roll in as odometers and land on their real values, and a
short ray burst fires when the HU stamp lands.

Every figure in the reel comes from this repository: the findings, file names and sizes from
`site/src/data/samples.json`, the header bytes from running `scripts/make_site_samples.py`
(layout in `src/holup/gguf.py`), the rule ids from `docs/rules.md`, and the exit codes, formats,
GGUF versions and dependency from `README.md`. The two sample files are synthetic.

Type is Geist Mono (SIL Open Font License 1.1), converted to outlines.

## First cut

`reel.svg`, `reel.mp4` and `poster.png` in this folder are the first cut, kept unchanged: 10 scenes
in 27.9 seconds with the typed wordmark, the paper and ink lockups and the closing lockup, MP4 at
1920x1080.
