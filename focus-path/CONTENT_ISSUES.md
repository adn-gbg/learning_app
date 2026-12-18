# Issues found in the content files

The content files are the source of truth and have not been edited by the app's author.

## Fixed in the latest files (reported earlier, now resolved)
- M-11 said PPO is in R-15; it now says R-16.
- R-11 said reinforcement learning is in R-14; it now says R-15.
- The alias "expectation" and the alias "standard deviation" were each defined twice; each is now defined once.
- The core path and the star now match: 38 cards in the AI track, 35 in the fraud track (checked by a test).

## Checked and fine
- Both files give the counts in spec 3.2 (AI 113 cards, 453 lessons, 234 terms; fraud 52, 193, 117).
- Every lesson in Appendix A is covered by the card it points to, and the reverse, in both files.
- Every card mentioned in text exists. No alias is defined twice in the fraud glossary.

## For information, not errors
- Four fraud glossary terms never appear in a card, so they are never underlined: case management, false negative, layering, true positive. Seven AI terms are in the same position (E[x], FLOPS, data loader, query key value, speculative decoding, vanishing gradient, ∝). They still show in the glossary page and in search.
- The fraud core path note says to read E-08, E-18 and E-19 first. The app links those cards, and switches to the AI track when you open one.
- After the link edits (see `LINK_PROPOSALS.md`): card F-02 lists the MITRE F3 project page twice, and card F-32 may need its wording checked against SR 26-2, which a search says replaced SR 11-7 in April 2026.
