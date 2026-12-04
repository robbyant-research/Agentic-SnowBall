# SnowBall project site

Open `index.html` in a browser, or serve the directory with `python -m http.server 8765 --bind 127.0.0.1`. The site has no build step or runtime dependencies. Its demo, paper, figures, and fonts use relative paths.

## Sources

- The included preprint is the author-supplied December 2 revision. The results reproduce Tables 1–3 and Figures 4–7. The total token and decision curves on Franka use the ten-success series for Figure 5b.
- The cross-task library graphs are a vector export from Figure 4. The Franka stills use the camera crops from the paper. The Piper, UR and ARX setup photos are author-supplied overhead views, oriented and cropped for the page.
- The cross-layout examples show original 640 × 480 observations from Rounds 1 and 2 of the 5090 RoboDojo runs. The Round 2 receipts cite earlier knowledge for Fold Clothes (`e000138`, `e000640`), Align Blocks (`e000145`, `e000256`), Make Kong (`e000452`, `e000506`) and Build Tower (`e000571`, `e000697`). The Make Kong example describes the local tile interaction.
- The Make Toast animation uses continuous head and wrist camera renders from a 5090 simulation replay of the original 60 accepted commands on RoboDojo Make Toast layout 31. No policy was called. Steps 0, 40, 47 and 60 passed the original body-state check with matching physics counters, and the preview overlays the original step-40 observation. The later lever evidence is from the original trace (tilted press endpoint 1571 and after-withdrawal observation 2954). See Figure 2 and Supplement D.
- The demo is the approved 1080p cut. Music is *Goldberg Variations, BWV 988, Aria* by J. S. Bach, performed by Kimiko Ishizaka for [Open Goldberg Variations](https://opengoldbergvariations.org/) under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- Inter and Newsreader are distributed under the SIL Open Font License. Both license files are in `assets/`.
