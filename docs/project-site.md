# SnowBall project site

From the repository root, run `python -m http.server 8765 --bind 127.0.0.1` and open <http://127.0.0.1:8765/>. The site has no build step, runtime dependencies, or external media embeds. All paths are relative to the site folder.

## Source notes

- `assets/snowball-paper.pdf` is the author-update preprint supplied for this project. The abstract and author list follow that PDF. Page links point to its figures and experimental sections.
- `assets/snowball-demo.mp4` is the previously approved 1080p version. Music is *Goldberg Variations, BWV 988, Aria* by J. S. Bach, performed by Kimiko Ishizaka for [Open Goldberg Variations](https://opengoldbergvariations.org/), released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- The execution panel reconstructs recorded observations from RoboDojo Make Toast run `make_toast_snowball_dual_fast50_20261114_t05_make_toast_20261114T225303`. It uses head and left-wrist camera captures at observation boundaries. The dashed line is the requested displacement (`e000033`). The measured approach endpoint is `e000160`, the projected planned motion is `e000171`, and the observed grasp and lift are `e000203` and `e000250`. The blue overlay and inset use the same calibrated head-camera projection. The web sequence steps between these observations.
- The experience-library walkthrough follows Figure E1, with `r35` selected at preparation and `r38` written after reviewing the later red and blue button trials. The three cross-task case cards and the same-task toast example link to the relevant pages of the paper.
- Inter and Newsreader are bundled under the SIL Open Font License. Their license files are in `assets/`.
