# Identity reel

`reel.svg` is the motion identity of holup: 10 scenes in 27.9 seconds, looping. It is drawn
in code (SVG and CSS, no video, no script), so GitHub plays it inline. `reel.mp4` is the same reel
at 1920x1080 and 30 fps for sharing, and `poster.png` is its closing frame. With reduced motion
turned on, the SVG shows the closing frame as a still.

Scenes:
1. The HU mark types on.
2. The mark on paper and on ink.
3. A report card for fast-instruct.gguf, finding rows type on, the HOL UP stamp lands.
4. The first 24 bytes of tiny-llama.gguf: magic, version, tensor count, metadata count.
5. All 38 rules, lit group by group: structure, chat template, metadata.
6. The CLI scanning the two sample files.
7. tiny-llama.gguf gets the CLEARED stamp.
8. The three exit codes.
9. Spec sheet.
10. Closing lockup.

Every figure in the reel comes from this repository: the findings, file names and sizes from
`site/src/data/samples.json`, the header bytes from running `scripts/make_site_samples.py`
(layout in `src/holup/gguf.py`), the rule ids from `docs/rules.md`, and the exit codes, formats,
GGUF versions and dependency from `README.md`. The two sample files are synthetic.

Type is Geist Mono (SIL Open Font License 1.1), converted to outlines.
