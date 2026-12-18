# Link check on the version 3 content files (16 December 2026)

**Nothing has been changed.** The version 3 content files replaced the ones that had the earlier link fixes, so the
fixes are gone. The check covers 290 unique links (now including each card's "Read for this card" links and the deep
dives): 249 ok, 29 redirected, 4 blocked by this network's web filter (not checked), 8 failed. Full list: `link_report.md`
(not in git; re-create with `scripts/check_links.py`).

| Link | Cards | Result | Proposal (same as the approved fix last time) |
|---|---|---|---|
| ctid.mitre.org/fraud/MITRE%20F3%20Design%20Principles%20and%20Methodology.pdf | F-02 | HTTP 404 | https://ctid.mitre.org/projects/fight-financial-fraud/ |
| owasp.org/www-community/attacks/Phishing | F-07 | HTTP 404 | https://developer.mozilla.org/en-US/docs/Web/Security/Attacks/Phishing, label "MDN: phishing" |
| federalreserve.gov/supervisionreg/srletters/SR1107.htm | F-32 | HTTP 404 | https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm, and check the wording still fits |
| bentoml.com/llm, nlp.stanford.edu/IR-book/, idebku.ojk.go.id, the Instagram engineering post | E-12, E-15, I-01, I-08, I-10; E-05, S-17, S-18; F-13; S-29 | DNS or SSL errors | Likely this network. Re-check elsewhere |
| fatf-gafi.org cyber-enabled fraud page | F-09, F-40, F-45, F-46 | HTTP 403 | Probably fine in a browser |

Redirects (29): mostly the same as last time, plus new ones; one is from the deep dives (the Anthropic cookbook link in
E-18 and E-19 moved to `claude-cookbooks`). Those are only address updates.

---

# Applied after the version 2 check (16 December 2026, before the version 3 content swap)

**Applied with your approval:** the three replacements (F-02, F-32, F-07) and 27 of the 28 redirect updates, in both
content files (the originals in `ai_learning/` and the copies in `content/`, which are identical). Only web addresses
changed, plus one link label: "OWASP phishing and social engineering" became "MDN: phishing" because the OWASP page is
gone. The files as they were before are in `backups/*.before-links.md` (not in git). Counts, parsing and all 369 tests
are unaffected.

**Left as it was on purpose:** https://modelcontextprotocol.io (E-19). It still works, and its redirect target contains a
release date (`/docs/2026-07-28/...`) that would go stale again.

**Re-check after the edits (211 unique links):** 201 ok, 1 redirected (the one above), 4 blocked by this network's web
filter, 5 failed. The 5 failures look like this network, not dead pages: bentoml.com, nlp.stanford.edu/IR-book,
the Instagram engineering post, idebku.ojk.go.id (all SSL or DNS errors), and fatf-gafi.org (HTTP 403, it refuses scripts).
Open them by hand or re-run `scripts/check_links.py` from another network. Not changed.

Two things to look at in the content: card F-02 now lists the MITRE F3 project page twice (once as "MITRE Fight Fraud
Framework", once as "MITRE F3 design principles"), and card F-32 still describes the model-risk guidance in words written
for SR 11-7, which a search says was replaced by SR 26-2 in April 2026 (not checked against the letter itself).

---

# Original proposals (kept for the record)

Run on 16 December 2026 over both content files (212 unique links): 172 ok, 28 redirected, 4 blocked by this
network's web filter (not checked), 8 failed. **Nothing has been changed in the content files.** Approve what
you want and the edits can be made. Full list: `link_report.md` (not in git; re-create with `scripts/check_links.py`).

## Failed (8)

| Link | Cards | What happened | Proposal |
|---|---|---|---|
| ctid.mitre.org/fraud/MITRE%20F3%20Design%20Principles%20and%20Methodology.pdf | F-02 | HTTP 404 from here (a web search still lists this address) | Use the F3 project page https://ctid.mitre.org/projects/fight-financial-fraud/ (checked: ok, and already in Appendix B), or re-check the PDF from another network |
| federalreserve.gov/supervisionreg/srletters/SR1107.htm | F-32 | HTTP 404 (also in lower case). Search results say SR 11-7 was superseded by SR 26-2 on 17 April 2026 | https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm (checked: ok). Confirm the content wording still fits |
| owasp.org/www-community/attacks/Phishing | F-07 | HTTP 404. The old OWASP wiki page now redirects to an archive front page | https://developer.mozilla.org/en-US/docs/Web/Security/Attacks/Phishing (checked: ok) |
| bentoml.com/llm | E-12, E-15, I-01, I-08, I-10 | DNS lookup failed (same as the first run) | Likely this network. Re-check from another network before changing |
| nlp.stanford.edu/IR-book/ | E-05, S-17, S-18 | SSL error (same as the first run) | Likely this network or a server fault. Re-check elsewhere |
| instagram-engineering.com/...adf2e22da2ad | S-29 | SSL handshake timeout (same as the first run) | Re-check elsewhere |
| idebku.ojk.go.id | F-13 | SSL handshake timeout | Likely this network. Re-check elsewhere |
| fatf-gafi.org/.../cyber-enabled-fraud-digitalisation-ml-tf-pf-risks.html | F-09, F-40, F-45, F-46 | HTTP 403 for the whole site (it refuses scripts) | Probably fine in a browser. Open one by hand to confirm |

## Blocked by the web filter, so not checked (4)
ollama.com, ollama.com/library, spinningup.openai.com, pinecone.io/learn/. Open them by hand or re-check from another network.

## Redirected, still working (28): update to the final address if you like
mml-book.com to https://mml-book.github.io/ ; docs.vllm.ai to .../en/latest/ ; docs.sglang.ai to https://docs.sglang.io/ ;
dvc.org/doc to https://doc.dvc.org/ ; pytorch.org/tutorials (two links) to docs.pytorch.org/... ;
the three 3blue1brown.com/topics/... links to https://www.3blue1brown.com/?topic=calculus, linear-algebra, neural-networks ;
aws.amazon.com/builders-library/ to https://builder.aws.com/learn/topics/builders-library ;
docs.docker.com/get-started/ to https://docs.docker.com/learn/ ; docs.github.com/actions to .../en/actions ;
anthropic.com/engineering/building-effective-agents to https://www.anthropic.com/research/building-effective-agents ;
www.drools.org to https://kie.apache.org/ ; and about a dozen "add /latest/ or /stable/" changes (redis, ragas, lightgbm,
pytorch-geometric, the Hugging Face course links, the GitLab postmortem address, CMU 15-445). The full list with exact
addresses is in `link_report.md`.
