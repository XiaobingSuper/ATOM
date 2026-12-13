window.BENCHMARK_DATA = {
  "lastUpdate": 1797152036911,
  "repoUrl": "https://github.com/XiaobingSuper/ATOM",
  "entries": {
    "Benchmark": [
      {
        "commit": {
          "author": {
            "email": "zufa.yu@amd.com",
            "name": "zufayu",
            "username": "zufayu"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T12:41:15+08:00",
          "tree_id": "9c864ded1dfffce9b50c542b21a95aa221085a73",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1794983572595,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 3047.68,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=548582 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.31,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=548582 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=548582 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.66,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=548582 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=548582 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 9958.82,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1792588 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.57,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1792588 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 2.65,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1792588 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 3.51,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1792588 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1792588 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 5082.94,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=914930 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=914930 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=914930 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.59,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=914930 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=914930 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 7997.91,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1439623 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1439623 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1439623 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.07,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1439623 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1439623 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 9636.87,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1734636 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.8,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1734636 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.39,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1734636 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.89,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1734636 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1734636 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 3007.32,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=541317 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.32,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=541317 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=541317 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.83,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=541317 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=541317 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 9899.94,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1781990 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.58,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1781990 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 2.75,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1781990 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 4.18,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1781990 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1781990 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 5062.96,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=911332 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=911332 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=911332 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.93,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=911332 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=911332 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 7564.42,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1361595 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1361595 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.94,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1361595 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 2.07,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1361595 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1361595 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 9074.05,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1633329 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.85,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1633329 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.7,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1633329 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 3.62,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1633329 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1633329 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 3029.94,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=545390 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.32,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=545390 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=545390 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.7,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=545390 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=545390 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 9987.44,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1797739 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.57,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1797739 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 2.64,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1797739 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 3.43,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1797739 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1797739 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 5091.78,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=916521 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=916521 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=916521 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.6,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=916521 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=916521 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 7936.81,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1428626 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1428626 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1428626 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.05,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1428626 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1428626 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 9678,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1742040 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.8,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1742040 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.39,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1742040 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.88,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1742040 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1742040 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44243299270"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1795051388642,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 2324.63,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=418433 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=418433 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=418433 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=418433 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=418433 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 7231.32,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1301638 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 2.17,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1301638 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 3.66,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1301638 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 4.6,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1301638 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1301638 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 3835.77,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=690439 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=690439 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=690439 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.79,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=690439 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=690439 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 5812.14,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1046186 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1046186 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 1.05,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1046186 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.4,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1046186 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1046186 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 6847.5,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1232550 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 1.12,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1232550 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.95,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1232550 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 2.55,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1232550 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1232550 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 2338.93,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=421007 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=421007 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=421007 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.51,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=421007 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=421007 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 7156.83,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1288230 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 2.19,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1288230 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 3.68,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1288230 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 4.59,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1288230 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1288230 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 3883.42,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699015 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699015 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.62,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699015 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699015 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699015 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 5918.41,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1065314 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.64,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1065314 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 1.03,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1065314 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1065314 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1065314 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 6893.87,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1240896 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 1.12,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1240896 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.93,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1240896 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 2.52,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1240896 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1240896 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 2329.34,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=419281 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=419281 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=419281 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.52,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=419281 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=419281 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 7142.47,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1285645 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 2.19,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1285645 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 3.68,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1285645 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 4.61,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1285645 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1285645 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 3859.41,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=694693 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=694693 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=694693 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=694693 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=694693 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 5908.88,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1063598 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.64,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1063598 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 1.03,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1063598 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.38,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1063598 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1063598 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 6949.34,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1250882 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 1.11,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1250882 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.93,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1250882 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 2.5,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1250882 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1250882 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44426277992"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1795223429029,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 3030.12,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=545422 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.31,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=545422 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=545422 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.64,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=545422 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=545422 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 9771.47,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1758864 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.6,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1758864 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 2.73,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1758864 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 3.58,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1758864 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1758864 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 5094.46,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=917003 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=917003 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=917003 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=917003 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=917003 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 7967.98,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1434236 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1434236 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1434236 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.09,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1434236 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1434236 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 9571.89,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1722940 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.8,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1722940 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.4,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1722940 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.91,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1722940 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1722940 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 3094.61,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=557029 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.31,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=557029 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=557029 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.67,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=557029 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=557029 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 10335.13,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1860324 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.51,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1860324 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 2.58,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1860324 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 3.3,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1860324 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1860324 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 5177.78,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=932000 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=932000 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=932000 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=932000 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=932000 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 8169.28,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1470471 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1470471 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.74,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1470471 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 0.98,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1470471 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1470471 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 10094.58,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1817024 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1817024 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.32,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1817024 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 1.77,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1817024 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1817024 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 3114.41,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=560594 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=560594 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=560594 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=560594 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=560594 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 10371.49,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1866868 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.51,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1866868 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 2.58,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1866868 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 3.37,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1866868 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1866868 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 5209.66,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=937738 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=937738 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=937738 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.57,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=937738 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=937738 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 8022.29,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1444012 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1444012 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1444012 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.08,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1444012 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1444012 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 9659.88,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1738778 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.79,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1738778 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.39,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1738778 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.84,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1738778 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1738778 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44839863677"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1795306226293,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 3148.17,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=566671 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=566671 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=566671 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=566671 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=566671 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 10395.22,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1871140 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.5,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1871140 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 2.56,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1871140 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 3.29,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1871140 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1871140 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 5248.82,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=944787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=944787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=944787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.52,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=944787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=944787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 8276.43,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1489757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1489757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.73,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1489757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 0.99,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1489757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1489757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 9918.81,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1785385 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1785385 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.35,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1785385 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.82,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1785385 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1785385 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 3152.78,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=567501 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=567501 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=567501 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.44,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=567501 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=567501 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 10339.68,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1861143 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.51,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1861143 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 2.58,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1861143 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 3.31,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1861143 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1861143 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 5241.36,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=943444 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=943444 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=943444 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=943444 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=943444 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 8302.76,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1494496 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1494496 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.73,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1494496 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 0.96,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1494496 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1494496 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 10003.84,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1800692 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1800692 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.34,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1800692 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 1.76,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1800692 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1800692 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 3120.94,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=561769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=561769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=561769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.39,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=561769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=561769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 10316.88,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1857039 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.51,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1857039 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 2.59,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1857039 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 3.32,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1857039 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1857039 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 5238.29,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=942892 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=942892 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=942892 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=942892 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=942892 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 8291.68,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1492503 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1492503 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.73,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1492503 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 0.97,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1492503 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1492503 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 9970.11,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1794620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1794620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.34,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1794620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.79,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1794620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1794620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/44959293131"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1795394944302,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 4974.2,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=895356 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.19,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=895356 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.25,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=895356 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.55,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=895356 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=895356 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 16391.44,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2950459 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 0.95,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2950459 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 1.67,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2950459 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 2.96,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2950459 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2950459 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 7987.14,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1437686 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.23,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1437686 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.31,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1437686 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.44,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1437686 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1437686 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 12951,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2331180 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.29,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2331180 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2331180 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 0.95,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2331180 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2331180 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 16071.94,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2892949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2892949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 0.86,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2892949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.58,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2892949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2892949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 4993.16,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=898769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.19,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=898769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.25,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=898769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=898769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=898769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 16549.17,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2978851 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 0.94,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2978851 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 1.66,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2978851 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 2.84,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2978851 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2978851 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 8003.54,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1440637 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.23,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1440637 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.31,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1440637 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.4,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1440637 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1440637 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 12642.89,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2275720 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.29,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2275720 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2275720 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 0.97,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2275720 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2275720 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 15248.16,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2744669 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2744669 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 0.92,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2744669 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 1.96,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2744669 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2744669 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 5005.32,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=900957 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.19,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=900957 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.24,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=900957 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=900957 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=900957 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 16488.57,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2967943 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 0.95,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2967943 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 1.66,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2967943 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 2.77,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2967943 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2967943 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 7958.43,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1432517 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.23,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1432517 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.32,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1432517 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1432517 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1432517 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 12195.87,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2195257 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2195257 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2195257 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.07,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2195257 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2195257 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 15838.49,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2850929 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2850929 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 0.87,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2850929 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.93,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2850929 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2850929 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45083407887"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1795497343449,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 2335.41,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420373 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420373 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420373 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420373 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420373 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 7178.03,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1292045 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 2.19,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1292045 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 3.68,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1292045 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 4.56,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1292045 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1292045 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 3888.12,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699861 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699861 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699861 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699861 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699861 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 5809.86,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1045774 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1045774 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 1.05,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1045774 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.41,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1045774 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1045774 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 6910.37,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1243866 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 1.12,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1243866 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.94,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1243866 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 2.53,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1243866 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1243866 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 2333.92,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420105 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420105 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420105 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420105 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420105 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 7159.73,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1288751 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 2.19,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1288751 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 3.69,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1288751 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 4.6,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1288751 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1288751 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 3874.26,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=697367 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=697367 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=697367 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=697367 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=697367 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 5863.59,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1055446 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1055446 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 1.04,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1055446 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.37,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1055446 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1055446 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 6921.16,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1245808 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 1.11,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1245808 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.94,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1245808 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 2.5,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1245808 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1245808 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 2335.08,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420314 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420314 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420314 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420314 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420314 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 7195.09,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1295116 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 2.18,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1295116 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 3.67,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1295116 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 4.54,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1295116 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1295116 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 3877.38,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=697929 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=697929 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=697929 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=697929 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=697929 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 5828.66,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1049158 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1049158 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 1.05,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1049158 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.39,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1049158 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1049158 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 6903.78,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1242680 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 1.12,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1242680 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.94,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1242680 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 2.48,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1242680 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1242680 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45322662353"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1795577213791,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 3726.5,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=670770 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.26,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=670770 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.33,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=670770 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=670770 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=670770 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 14220.72,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2559729 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.1,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2559729 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 1.82,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2559729 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 2.3,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2559729 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2559729 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 6764.98,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1217696 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.28,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1217696 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.4,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1217696 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1217696 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1217696 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 11147.28,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2006511 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2006511 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.55,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2006511 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 0.74,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2006511 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2006511 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 13701.71,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2466307 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.56,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2466307 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 0.97,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2466307 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.36,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2466307 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2466307 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 3791.48,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=682467 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.25,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=682467 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.33,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=682467 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=682467 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=682467 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 14275.69,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2569624 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.1,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2569624 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 1.81,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2569624 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 2.2,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2569624 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2569624 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 6888.12,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1239862 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.28,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1239862 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.39,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1239862 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.44,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1239862 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1239862 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 11467.11,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2064080 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.33,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2064080 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2064080 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 0.7,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2064080 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2064080 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 13878.52,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2498134 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.55,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2498134 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 0.96,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2498134 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 1.29,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2498134 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2498134 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 3789.41,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=682093 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.25,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=682093 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.33,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=682093 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=682093 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=682093 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 14100.79,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2538143 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.11,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2538143 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 1.83,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2538143 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 2.32,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2538143 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2538143 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 6856.76,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1234216 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.28,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1234216 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.39,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1234216 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.44,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1234216 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1234216 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 11443.07,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2059752 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.33,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2059752 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2059752 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 0.7,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2059752 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2059752 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 13779.09,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2480236 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.56,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2480236 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 0.97,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2480236 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.34,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2480236 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2480236 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45530529047"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1795662291363,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 2358.72,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=424569 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.4,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=424569 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=424569 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.51,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=424569 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=424569 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 7315.88,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1316858 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 2.14,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1316858 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 3.62,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1316858 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 4.59,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1316858 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1316858 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 3908.04,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=703447 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=703447 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.62,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=703447 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=703447 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=703447 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 5929.21,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1067257 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.64,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1067257 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 1.03,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1067257 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.39,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1067257 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1067257 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 7016.52,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1262973 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 1.1,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1262973 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.92,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1262973 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 2.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1262973 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1262973 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 2356.29,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=424132 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=424132 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=424132 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.51,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=424132 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=424132 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 7311.93,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1316148 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 2.14,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1316148 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 3.62,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1316148 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 4.52,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1316148 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1316148 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 3914.08,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=704534 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=704534 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.62,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=704534 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=704534 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=704534 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 5894.2,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1060956 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.64,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1060956 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 1.04,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1060956 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.41,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1060956 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1060956 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 7004.39,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1260791 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 1.1,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1260791 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.92,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1260791 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 2.47,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1260791 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1260791 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 2361.77,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=425118 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.4,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=425118 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=425118 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.51,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=425118 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=425118 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 7276.22,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1309719 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 2.15,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1309719 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 3.65,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1309719 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 4.62,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1309719 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1309719 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 3926.68,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=706803 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=706803 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.62,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=706803 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.75,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=706803 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=706803 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 5880.96,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1058573 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1058573 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 1.03,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1058573 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.39,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1058573 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1058573 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 6985.36,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1257364 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 1.1,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1257364 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.92,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1257364 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 2.52,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1257364 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1257364 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45737620320"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1795747975219,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 2317.59,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=417166 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=417166 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=417166 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.55,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=417166 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=417166 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 7090.77,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1276339 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 2.21,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1276339 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 3.72,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1276339 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 4.67,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1276339 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1276339 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 3861.74,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=695113 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=695113 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=695113 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.78,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=695113 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=695113 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 5736.36,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1032544 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.66,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1032544 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 1.07,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1032544 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1032544 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1032544 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 6808.18,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1225472 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 1.13,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1225472 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.97,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1225472 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 2.52,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1225472 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1225472 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 2323.24,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=418183 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=418183 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=418183 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=418183 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=418183 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 7099.19,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1277855 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 2.21,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1277855 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 3.72,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1277855 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 4.59,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1277855 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1277855 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 3844.18,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=691952 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=691952 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=691952 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=691952 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=691952 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 5795.27,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1043149 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.66,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1043149 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 1.06,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1043149 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.45,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1043149 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1043149 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 6792.35,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1222623 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 1.14,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1222623 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.99,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1222623 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 2.61,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1222623 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1222623 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 2346.08,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=422295 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=422295 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=422295 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.6,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=422295 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=422295 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 7110.83,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1279949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 2.21,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1279949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 3.71,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1279949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 4.55,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1279949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1279949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 3844.66,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=692039 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=692039 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=692039 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=692039 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=692039 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 5788.81,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1041986 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.66,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1041986 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 1.05,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1041986 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.42,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1041986 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1041986 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 6801.84,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1224331 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 1.13,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1224331 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.96,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1224331 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 2.51,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1224331 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1224331 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/45923508985"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1795833364496,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 4880.92,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=878565 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.19,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=878565 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.26,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=878565 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.69,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=878565 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=878565 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 15974.35,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2875383 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 0.98,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2875383 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 1.73,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2875383 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 2.86,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2875383 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2875383 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 7568.7,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1362366 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.25,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1362366 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1362366 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.61,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1362366 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1362366 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 12873.49,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2317228 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.29,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2317228 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2317228 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 0.92,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2317228 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2317228 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 15584.78,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2805261 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2805261 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 0.89,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2805261 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 2.07,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2805261 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2805261 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 5137.72,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=924790 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.18,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=924790 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.24,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=924790 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.62,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=924790 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=924790 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 15240.78,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2743341 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.02,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2743341 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 1.87,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2743341 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 3.6,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2743341 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2743341 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 7961.52,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1433074 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.23,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1433074 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.32,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1433074 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1433074 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1433074 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 12412.66,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2234278 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2234278 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.52,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2234278 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.03,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2234278 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2234278 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 14348.9,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2582802 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2582802 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 0.99,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2582802 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 2.05,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2582802 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2582802 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 5122.07,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=921972 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.18,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=921972 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.24,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=921972 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.61,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=921972 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=921972 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 17293.47,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=3112824 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 0.9,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=3112824 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 1.59,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=3112824 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 2.84,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=3112824 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=3112824 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 7937.73,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1428791 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.23,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1428791 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.32,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1428791 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.62,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1428791 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1428791 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 13425.29,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2416553 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.28,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2416553 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2416553 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.01,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2416553 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2416553 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 16100.61,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2898109 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2898109 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 0.88,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2898109 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 2.06,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2898109 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2898109 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46092286624"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1795913037316,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 2335.98,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420477 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420477 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420477 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.79,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420477 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=420477 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 7241.87,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1303536 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 2.17,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1303536 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 3.64,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1303536 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 4.55,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1303536 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1303536 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 3822.61,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=688069 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=688069 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=688069 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 1.06,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=688069 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=688069 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 5730.47,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1031484 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.66,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1031484 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 1.08,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1031484 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.69,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1031484 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1031484 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 6935.64,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1248415 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 1.11,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1248415 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.94,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1248415 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 2.51,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1248415 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1248415 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 2317.81,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=417205 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=417205 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=417205 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.61,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=417205 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=417205 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 7299.18,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1313852 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 2.15,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1313852 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 3.63,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1313852 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 4.52,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1313852 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1313852 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 3897.13,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=701483 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=701483 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.62,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=701483 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=701483 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=701483 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 5855.72,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1054030 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1054030 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 1.04,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1054030 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.45,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1054030 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1054030 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 6892.56,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1240661 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 1.12,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1240661 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.95,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1240661 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 2.58,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1240661 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1240661 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 2348.72,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=422769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=422769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=422769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.66,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=422769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=422769 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 7322.62,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1318072 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 2.14,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1318072 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 3.61,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1318072 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 4.5,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1318072 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1318072 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 3887.79,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699802 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699802 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699802 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 1.01,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699802 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=699802 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 5864.74,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1055654 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1055654 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 1.05,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1055654 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1055654 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1055654 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 6971.03,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1254786 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 1.11,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1254786 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.93,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1254786 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 2.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1254786 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1254786 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46201904311"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1796118449981,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 3579.1,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=644238 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.27,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=644238 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=644238 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.38,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=644238 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=644238 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 13084.68,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2355242 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.19,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2355242 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 1.94,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2355242 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 2.54,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2355242 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2355242 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 6502.86,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1170515 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.29,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1170515 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.42,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1170515 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1170515 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1170515 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 10521.69,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1893905 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1893905 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.58,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1893905 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1893905 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1893905 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 12726.26,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2290726 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.6,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2290726 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.04,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2290726 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.5,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2290726 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2290726 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 3569.1,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=642438 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.27,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=642438 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=642438 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.38,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=642438 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=642438 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 13256.42,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2386155 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.18,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2386155 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 1.92,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2386155 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 2.49,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2386155 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2386155 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 6539.56,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1177121 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.29,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1177121 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1177121 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1177121 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1177121 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 10849.79,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1952963 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1952963 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.57,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1952963 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 0.75,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1952963 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1952963 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 13169.1,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2370438 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.58,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2370438 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.01,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2370438 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 1.43,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2370438 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2370438 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 3614.64,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=650635 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.26,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=650635 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=650635 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.38,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=650635 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=650635 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 13487.44,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2427740 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.16,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2427740 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 1.91,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2427740 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 2.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2427740 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2427740 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 6552.91,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1179523 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.29,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1179523 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1179523 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1179523 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1179523 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 10631.19,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1913614 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1913614 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.58,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1913614 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1913614 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1913614 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 12799.76,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2303956 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.59,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2303956 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.03,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2303956 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2303956 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2303956 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46607075654"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1796228210971,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 2419.18,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=435453 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.39,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=435453 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=435453 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.58,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=435453 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=435453 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 8056.71,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1450207 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.94,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1450207 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 3.34,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1450207 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 4.38,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1450207 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1450207 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 4019.51,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=723511 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=723511 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.6,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=723511 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.79,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=723511 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=723511 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 6310.51,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1135891 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.6,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1135891 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.98,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1135891 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.43,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1135891 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1135891 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 7855.16,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1413928 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.97,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1413928 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.72,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1413928 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 2.38,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1413928 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1413928 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 2429.85,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=437373 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.39,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=437373 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=437373 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.66,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=437373 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=437373 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 8053.09,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1449556 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.94,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1449556 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 3.32,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1449556 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 4.29,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1449556 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1449556 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 4073.52,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=733233 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=733233 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.59,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=733233 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.79,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=733233 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=733233 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 6357.22,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1144299 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.59,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1144299 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.97,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1144299 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.35,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1144299 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1144299 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 7680.3,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1382454 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 1,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1382454 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.76,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1382454 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 2.39,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1382454 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1382454 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 2412.98,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=434337 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.39,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=434337 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=434337 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.61,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=434337 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=434337 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 8007.67,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1441380 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.95,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1441380 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 3.41,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1441380 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 4.54,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1441380 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1441380 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 4088.64,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=735955 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=735955 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.58,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=735955 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=735955 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=735955 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 6487.63,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1167773 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.58,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1167773 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.94,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1167773 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.3,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1167773 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1167773 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 7838.74,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1410974 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.98,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1410974 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.72,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1410974 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 2.4,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1410974 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1410974 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/46909039017"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1796331040536,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 1977.55,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=355959 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=355959 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 1.59,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=355959 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 3.83,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=355959 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=355959 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 6456.16,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1162109 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 2.42,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1162109 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 4.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1162109 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 7.16,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1162109 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1162109 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 3514.61,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=632629 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=632629 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 1.27,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=632629 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 3.06,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=632629 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=632629 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 5282.66,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=950879 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.71,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=950879 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 1.54,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=950879 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 3.64,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=950879 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=950879 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 6394.33,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1150980 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 1.2,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1150980 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 2.4,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1150980 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 4.68,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1150980 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1150980 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 1990.84,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=358352 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=358352 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 1.5,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=358352 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 3.55,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=358352 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=358352 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 6433.21,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1157978 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 2.43,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1157978 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 4.53,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1157978 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 7.05,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1157978 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1157978 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 3532.96,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=635932 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=635932 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 1.35,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=635932 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 3.27,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=635932 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=635932 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 5318.12,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=957261 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.71,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=957261 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 1.54,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=957261 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 3.6,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=957261 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=957261 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 6293.29,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1132792 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 1.22,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1132792 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 2.47,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1132792 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 4.89,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1132792 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1132792 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 2017.87,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=363217 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=363217 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 1.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=363217 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 3.45,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=363217 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=363217 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 6432.91,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1157924 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 2.43,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1157924 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 4.57,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1157924 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 7.07,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1157924 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1157924 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 3540.45,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=637281 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=637281 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 1.29,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=637281 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 3.18,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=637281 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=637281 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 5314.92,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=956685 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.71,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=956685 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 1.53,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=956685 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 3.62,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=956685 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=956685 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 6310.4,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1135872 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 1.22,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1135872 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 2.44,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1135872 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 4.82,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1135872 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1135872 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47184848996"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1796436265939,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 3183.23,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=572981 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=572981 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=572981 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.42,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=572981 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=572981 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 10623.63,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1912254 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1912254 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 2.53,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1912254 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 3.34,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1912254 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1912254 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 5266.69,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=948004 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=948004 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=948004 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=948004 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=948004 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 8354.81,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1503865 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1503865 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.72,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1503865 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 0.96,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1503865 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1503865 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 10128.41,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1823114 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1823114 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.33,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1823114 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.8,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1823114 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1823114 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 3143.48,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=565827 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=565827 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=565827 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=565827 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=565827 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 10521.82,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1893928 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.48,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1893928 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 2.55,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1893928 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 3.33,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1893928 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1893928 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 5254.37,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=945786 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=945786 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=945786 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=945786 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=945786 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 8269.46,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1488502 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1488502 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.73,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1488502 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1488502 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1488502 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 9995.04,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1799108 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1799108 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1799108 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 1.88,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1799108 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1799108 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 3129.54,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=563318 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=563318 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=563318 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=563318 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=563318 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 10248.42,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1844716 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.52,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1844716 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 2.65,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1844716 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 3.69,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1844716 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1844716 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 5280.92,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=950565 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=950565 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.44,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=950565 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.52,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=950565 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=950565 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 8365.67,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1505821 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1505821 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.72,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1505821 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 0.98,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1505821 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1505821 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 9938.45,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1788921 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1788921 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.35,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1788921 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.82,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1788921 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1788921 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47456865061"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1796519706583,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 5303,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=954540 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.18,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=954540 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.24,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=954540 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=954540 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=954540 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 16243.61,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2923850 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 0.96,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2923850 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 1.74,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2923850 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 3.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2923850 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2923850 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 8255.27,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1485949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.23,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1485949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.31,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1485949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1485949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1485949 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 13071.15,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2352807 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.28,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2352807 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.51,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2352807 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 0.99,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2352807 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2352807 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 15980.9,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2876562 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2876562 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 0.94,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2876562 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 2.36,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2876562 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2876562 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 5128.96,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=923213 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.18,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=923213 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.24,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=923213 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.66,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=923213 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=923213 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 14812.45,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2666241 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.05,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2666241 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 1.93,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2666241 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 3.62,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2666241 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2666241 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 7795.39,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1403170 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.24,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1403170 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.33,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1403170 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.7,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1403170 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1403170 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 12313.68,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2216463 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2216463 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2216463 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.06,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2216463 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2216463 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 15200.33,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2736059 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2736059 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 0.93,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2736059 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 2.31,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2736059 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2736059 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 4927.14,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=886886 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.19,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=886886 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.25,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=886886 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.71,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=886886 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=886886 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 15534.1,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2796138 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2796138 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 1.88,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2796138 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 3.55,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2796138 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2796138 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 8205.58,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1477005 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.23,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1477005 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.32,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1477005 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.61,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1477005 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1477005 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 13071.58,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2352884 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.28,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2352884 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2352884 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 0.95,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2352884 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2352884 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 16131.55,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2903679 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2903679 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 0.87,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2903679 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.8,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2903679 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2903679 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47585002097"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1796606696420,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 2237.24,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=402704 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.42,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=402704 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=402704 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.73,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=402704 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=402704 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 6587.47,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1185744 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 2.37,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1185744 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 4.01,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1185744 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 5.19,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1185744 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1185744 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 3759.28,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=676670 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=676670 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.65,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=676670 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.84,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=676670 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=676670 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 5538.71,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=996968 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.68,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=996968 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 1.1,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=996968 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.52,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=996968 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=996968 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 6455.44,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1161979 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 1.19,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1161979 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 2.09,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1161979 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 2.77,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1161979 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1161979 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 2313.17,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=416371 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=416371 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=416371 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=416371 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=416371 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 7137.97,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1284835 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 2.19,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1284835 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 3.74,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1284835 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 4.82,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1284835 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1284835 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 3820.11,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=687620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=687620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.64,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=687620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.8,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=687620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=687620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 5708.7,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1027566 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.66,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1027566 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 1.07,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1027566 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.48,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1027566 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1027566 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 6722.77,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1210099 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 1.14,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1210099 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 2.01,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1210099 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 2.7,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1210099 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1210099 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 2343.58,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=421844 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=421844 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=421844 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.51,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=421844 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=421844 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 7080.26,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1274446 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 2.21,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1274446 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 3.76,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1274446 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 4.89,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1274446 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1274446 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 3879.93,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=698388 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=698388 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=698388 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.78,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=698388 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=698388 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 5741.41,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1033454 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.66,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1033454 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 1.06,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1033454 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.45,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1033454 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1033454 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 6804.37,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1224787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 1.13,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1224787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.98,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1224787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 2.58,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1224787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1224787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47719643576"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1796714121163,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 5105.75,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=919035 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.18,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=919035 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.25,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=919035 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=919035 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=919035 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 16081.33,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2894639 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 0.97,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2894639 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 1.72,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2894639 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 2.91,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2894639 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2894639 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 8189.42,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1474095 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.23,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1474095 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.31,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1474095 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1474095 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1474095 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 13037.54,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2346757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.28,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2346757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2346757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 0.93,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2346757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2346757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 16381.13,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2948604 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2948604 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 0.85,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2948604 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.5,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2948604 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2948604 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 4926.69,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=886805 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.19,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=886805 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.24,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=886805 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=886805 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=886805 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 15995.89,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2879260 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 0.97,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2879260 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 1.75,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2879260 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 2.95,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2879260 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2879260 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 7793.42,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1402815 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.24,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1402815 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.32,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1402815 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.39,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1402815 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1402815 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 12759.56,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2296720 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.29,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2296720 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2296720 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 0.9,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2296720 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2296720 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 15403.72,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2772670 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2772670 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 0.94,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2772670 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 2.13,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2772670 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2772670 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 4857.15,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=874287 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.19,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=874287 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.26,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=874287 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=874287 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=874287 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 15011.02,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2701984 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.04,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2701984 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 1.84,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2701984 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 3.23,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2701984 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=2701984 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 7524.81,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1354466 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.25,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1354466 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.33,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1354466 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.38,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1354466 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=1354466 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 12724.34,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2290381 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.29,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2290381 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2290381 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 0.82,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2290381 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=2290381 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 15563.57,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2801443 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2801443 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 0.9,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2801443 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.71,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2801443 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=2801443 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/47998866843"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1796792005573,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 2528.96,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=455213 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.38,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=455213 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=455213 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=455213 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=455213 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 9927.72,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1786990 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.57,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1786990 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 2.61,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1786990 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 3.28,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1786990 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1786990 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 4511.13,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=812003 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.42,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=812003 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.55,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=812003 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.64,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=812003 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=812003 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 7635.29,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1374353 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1374353 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.8,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1374353 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.06,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1374353 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1374353 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 9452.31,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1701415 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.81,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1701415 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.41,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1701415 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.92,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1701415 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1701415 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 2561.19,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=461015 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=461015 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=461015 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=461015 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=461015 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 9801.59,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1764286 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.59,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1764286 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 2.64,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1764286 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 3.3,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1764286 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1764286 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 4565.09,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=821716 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.41,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=821716 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.55,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=821716 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.62,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=821716 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=821716 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 7568.78,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1362381 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1362381 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.81,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1362381 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.13,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1362381 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1362381 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 9382.57,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1688862 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.81,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1688862 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.42,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1688862 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 1.91,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1688862 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1688862 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 2523.16,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=454168 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.38,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=454168 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=454168 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=454168 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=454168 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 9760.78,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1756940 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.6,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1756940 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 2.66,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1756940 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 3.31,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1756940 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1756940 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 4503.92,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=810706 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.42,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=810706 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.55,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=810706 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=810706 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=810706 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 7600.22,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1368040 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1368040 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.79,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1368040 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 1.04,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1368040 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1368040 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 9363.86,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1685494 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.81,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1685494 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.42,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1685494 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.91,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1685494 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1685494 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48221505384"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1796892624106,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 3122.9,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=562122 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=562122 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=562122 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.49,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=562122 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=562122 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 10305.94,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1855069 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.51,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1855069 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 2.64,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1855069 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 3.63,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1855069 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1855069 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 5296.91,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=953443 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=953443 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=953443 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.59,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=953443 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=953443 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 8375.67,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1507620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1507620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.73,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1507620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.03,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1507620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1507620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 10021.15,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1803807 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1803807 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.36,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1803807 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.92,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1803807 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1803807 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 3156.01,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=568082 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=568082 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=568082 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.5,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=568082 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=568082 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 10631.14,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1913606 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.47,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1913606 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 2.54,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1913606 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 3.34,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1913606 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1913606 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 5286.78,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=951620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=951620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=951620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.55,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=951620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=951620 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 8428.33,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1517100 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1517100 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.73,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1517100 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.04,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1517100 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1517100 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 10156.22,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1828120 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1828120 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.33,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1828120 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 1.86,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1828120 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1828120 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 3152.82,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=567508 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=567508 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=567508 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.48,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=567508 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=567508 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 10871.17,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1956810 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.44,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1956810 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 2.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1956810 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 3.23,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1956810 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1956810 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 5227.5,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=940950 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=940950 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=940950 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=940950 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=940950 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 8494.34,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1528981 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.44,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1528981 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.71,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1528981 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 0.95,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1528981 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1528981 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 10347.17,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1862490 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.74,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1862490 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.3,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1862490 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.75,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1862490 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1862490 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48495989692"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1796984754715,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 2044.01,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=367922 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=367922 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=367922 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 2.52,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=367922 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=367922 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 6455.12,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1161922 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 2.42,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1161922 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 4.36,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1161922 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 6.6,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1161922 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1161922 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 3510.97,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=631974 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=631974 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.83,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=631974 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 1.96,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=631974 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=631974 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 5402.68,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=972482 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.7,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=972482 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 1.22,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=972482 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 2.36,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=972482 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=972482 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 6443.91,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1159903 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 1.19,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1159903 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 2.18,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1159903 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 3.73,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1159903 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1159903 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 2159.98,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=388796 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.44,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=388796 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.63,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=388796 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 3.22,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=388796 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=388796 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 6585.12,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1185322 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 2.38,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1185322 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 4.18,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1185322 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 6.14,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1185322 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1185322 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 3682.16,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=662789 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.51,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=662789 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.73,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=662789 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 2.56,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=662789 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=662789 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 5506.55,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=991179 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.69,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=991179 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 1.19,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=991179 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 2.96,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=991179 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=991179 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 6421.14,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1155806 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 1.2,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1155806 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 2.22,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1155806 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 4.34,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1155806 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1155806 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 2145.61,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=386209 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.44,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=386209 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.67,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=386209 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 3.34,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=386209 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=386209 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 6591.36,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1186445 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 2.38,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1186445 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 4.29,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1186445 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 6.44,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1186445 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1186445 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 3631.51,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=653672 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.52,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=653672 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.81,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=653672 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 3.19,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=653672 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=653672 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 5468.38,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=984309 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.69,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=984309 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 1.19,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=984309 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 2.71,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=984309 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=984309 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 6546.28,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1178330 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 1.18,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1178330 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 2.13,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1178330 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 3.65,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1178330 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1178330 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48750298707"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1797071824132,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 3101.47,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=558264 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=558264 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=558264 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.39,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=558264 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=558264 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 10293.05,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1852749 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.52,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1852749 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 2.63,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1852749 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 3.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1852749 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1852749 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 5273.93,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=949308 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=949308 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=949308 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=949308 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=949308 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 8369.6,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1506528 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1506528 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.73,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1506528 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 1.03,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1506528 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1506528 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 10195.08,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1835114 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.75,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1835114 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.32,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1835114 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.79,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1835114 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1835114 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 3147.25,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=566505 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=566505 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=566505 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.38,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=566505 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=566505 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 10432.66,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1877879 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.5,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1877879 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 2.6,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1877879 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 3.5,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1877879 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1877879 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 5187.54,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=933757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=933757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=933757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.58,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=933757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=933757 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 8156.83,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1468229 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.46,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1468229 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.75,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1468229 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.11,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1468229 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1468229 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 9995.89,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1799260 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.77,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1799260 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1799260 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 1.97,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1799260 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1799260 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 3167.59,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=570167 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=570167 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=570167 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.4,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=570167 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=570167 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 10715.58,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1928804 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.46,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1928804 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 2.51,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1928804 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 3.28,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1928804 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1928804 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 5305.89,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=955061 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.35,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=955061 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.44,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=955061 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.54,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=955061 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=955061 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 8423.84,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1516292 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1516292 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.72,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1516292 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 0.99,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1516292 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1516292 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 10267.59,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1848167 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.75,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1848167 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.31,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1848167 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.81,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1848167 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1848167 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/48956862584"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "zufayu",
            "username": "zufayu",
            "email": "zufa.yu@amd.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "ec17e6f8df7b54d47e9e951651265ab049af39ae",
          "message": "review-pr: publish the coverage verdict, and fail the gate when it cannot be checked (#3456)\n\n* review-pr: publish the coverage verdict, not just compute it\n\ntriage.py measures whether a diff fits one review pass, SKILL.md requires the\ncard to carry it, and _check_coverage_line gates that the card does. All three\nhave been in place since the port. No published review has ever carried the\nline.\n\nThe gate reads card.md. build_review assembles the body that is posted, and\nits prefix list named only \"Review:\" and \"Validation\". So the measurement was\ntaken, required, checked, and then dropped on the way out -- with every gate\ngreen, because they were watching the other copy.\n\nTwenty-one reviews went out this way. The one that mattered most was a\n10179-line, 54-file diff: it got two findings and no statement that two\nfindings on that much code are a sample rather than a sweep. _check_coverage_line's\nown docstring names this reader -- \"a reader cannot tell a card that omitted the\nline from one whose diff was small enough not to need it\" -- and that is exactly\nwho has been reading these.\n\nThe test fixture gains a Coverage line (asserting against an input that lacks\none proves nothing) and the new test pins both that it is published and that it\nsits above the findings index. Dropping \"Coverage:\" from the prefix list again\nturns it red.\n\ncheck_prompts.py 0 drift; selftest.sh 115 green; pytest 45 passed; black and\nruff clean.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): the coverage gate returned green when it read nothing\n\n`_check_coverage_line` compared the card's `Coverage:` line against the one\nStep 1 wrote into rules.txt. Three ways of reading nothing all returned `[]`,\nwhich the card gate cannot tell apart from a clean comparison:\n\n  - rules.txt missing or unreadable (`except OSError: return []`)\n  - rules.txt present but not Step 1's output (no `coverage:` line)\n  - `[diff-too-large]` -- GitHub refusing to serve a diff over 20000 lines\n\nThe third is the expensive one. That marker means the largest PR this bot can\never see, the exact case where \"the findings below are a sample, not a sweep\"\nhas to reach the reader -- and the card could omit coverage entirely and pass.\nA check that does not run looked exactly like a check that passed.\n\nNow: an unreadable or non-Step-1 rules.txt raises UNCHECKED-COVERAGE, and\n`[diff-too-large]` requires a coverage line on the card. `[underivable]` and\n`[derivation-failed]` keep returning `[]` and are named as the only entitled\nsilence: there Step 1 measured nothing, so no verdict exists for the card to\ndrop.\n\nSix selftest cases, four of them mutation-verified -- silencing any of the\nthree new paths, or widening the entitled-silence check to swallow\n`[diff-too-large]`, turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): say when a review could anchor nothing\n\nThe summary names the inline count only when there is one. With no anchors at\nall the block vanishes, so the review goes out with no inline comments and\nnothing saying any were expected.\n\nATOM#2152 -- 4546 lines over 8 files, the largest diff this bot has reviewed --\npublished six findings that way. Five cite no `path:line`; the sixth cites\nmerge-target files (`moe.py`, `loader.py`) the diff never touches, so\n`resolve_path` finds nothing to attach to. Six real findings, zero anchors,\nzero signal that the inline half of the review did not happen.\n\nThe surviving branch already argues this case against itself: \"an invisible\nfinding reads exactly like a finding that was never made.\" It stops one\ncondition short of its own reasoning -- partial invisibility is called out,\ntotal invisibility is not.\n\nNow a review with findings and no anchors says `0 of N finding(s) could be\nanchored to a line in this diff`, and says what anchoring needs. Mutation-\nverified: silencing the branch turns the test red. Dry-run against #2152's\nreal card emits exactly that line. 42 passed, 121 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* style: black the new anchor test\n\npsf/black@stable collapses the two-line .replace() call added with the\n0-anchor test. Formatting only.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): a diff GitHub refused to serve may not be called ordinary\n\nReview feedback on the previous commit: the `[diff-too-large]` branch checked\nonly that SOME coverage line was present, never what it said. So the softening\nthe measured path exists to refuse -- reporting a BEYOND ONE PASS diff as an\nordinary one -- walked straight through on the one diff large enough that\nGitHub would not serve it at all.\n\nOver 20000 lines is an order of magnitude past BIG_ADDED, so such a diff is\nBEYOND ONE PASS by definition and the card has to say the words.\n\nThe same review asked what the card should say when rules.txt has no line to\ncopy. Both messages now spell the line out verbatim instead of describing it.\n\nSeventh selftest case; mutation-verified (restoring the presence-only check\nturns it red). 122 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* fix(review-pr): match the coverage line the way the gate does, and drop two redundant reds\n\nReview feedback on 9113fd2 (all three verified before acting).\n\n1. The publisher reintroduced this PR's own bug one case over. The gate accepts\n   any line whose `strip().lower()` starts `coverage:`; `_line_starting` required\n   the exact prefix `Coverage:` at column 0. A card copying rules.txt's\n   `  coverage: ...` verbatim -- which SKILL.md's template asks for -- passed the\n   gate and lost the line on the way out. The new `[diff-too-large]` message made\n   it certain by spelling the hint in lower case. `_line_starting` now strips and\n   folds case, so gate and publisher accept the same line; the hint is written in\n   the card's own `Coverage:` form. Three new publisher cases (indented, lower\n   case, both).\n\n2. The two UNCHECKED-COVERAGE branches were a second red for a state already\n   blocked: the ledger gate (SKILL.md:380) opens rules.txt with no guard and exits\n   1 on LEDGER UNUSABLE, both before the card gate. Dropped, and the\n   `[diff-too-large]` case folded into the single card-line scan instead of a\n   second copy of the loop -- 72 lines to 44. Their selftest cases are replaced by\n   two that assert the ledger gate's exit code directly, because deleting a check\n   is only safe while the check replacing it is the one being measured.\n\n3. EMPTY-COVERAGE had no case at all: removing the branch left every test green.\n   Added one.\n\nComments at each site trimmed to what the code guarantees; the incident history\nlives in the commit log.\n\n124 green / 0 red, 43 publisher tests. Mutation-verified: restoring the strict\nprefix, dropping the `[diff-too-large]` branch, dropping the softening check, or\ndropping the empty check each turns tests red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: assert the anchor count, and finish the comment trim\n\nReview feedback on d177c3f (both items verified first).\n\n1. The anchor tests did not pin what they check. `test_a_review_that_anchors_nothing_says_so`\n   matched only the phrase, so dropping the count stayed green; nothing asserted the\n   line is ABSENT when some findings do anchor, so `elif loose:` degrading to\n   `if loose:` -- which emits the index block and the 0-of-N line together -- stayed\n   green too. Confirmed by running both mutations. Now the first asserts\n   `0 of 2 finding(s) could be anchored` (two of the fixture's findings fail to anchor,\n   not one) and the mixed-anchor test asserts the line is absent. Four mutations now\n   turn tests red: `elif`->`if`, dropping the count, silencing the branch, and\n   restoring `_line_starting`'s strict prefix.\n\n2. The previous commit message said the comments were trimmed; only triage.py was.\n   Trimmed the rest: _publish.py's coverage and 0-anchor blocks, selftest.sh's two\n   headers, and three test docstrings. Each now says what the code guarantees.\n\nAlso noted in review and confirmed here: fetch.sh:53-64 exits 1 when GitHub refuses a\ndiff over 20000 lines, so `[diff-too-large]` never reaches rules.txt in the run_one\npipeline. The branch is a backstop for a hand-run triage, not a live path; the PR\ndescription no longer calls it \"the surviving case\".\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: call the diff-too-large rule a policy, and finish the trim\n\nReview feedback on f984656 (verified before acting).\n\nThe `[diff-too-large]` comment claimed a 20000-line refusal is \"an order of\nmagnitude past BIG_ADDED, so BEYOND ONE PASS by definition\". That does not\nfollow, and the review is right: GitHub's cap counts every line of the diff\n(fetch.sh), while BIG_ADDED counts only non-test ADDED lines (triage.py:1236-38,\nBIG_ADDED = 500). A deletion-heavy or test-heavy refusal could measure as one\npass. The comment now says BEYOND is required by policy, and gives the reason\nthat does hold: the diff was never served, so a review of what could not be read\nis a sample whatever the counts would have said. Behaviour is unchanged.\n\nLast two history sites trimmed: `_line_starting`'s docstring and the\n`[diff-too-large]` selftest header.\n\n124 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: say policy in the message too, and describe anchoring exactly\n\nReview feedback on c119eb7 (both verified).\n\n1. The previous commit made the `[diff-too-large]` COMMENT say \"policy, not\n   measurement\" and left the SOFTENED-COVERAGE MESSAGE opening \"Step 1 measured\n   this diff as BEYOND ONE PASS\" -- in the one case where no measurement exists.\n   The opening clause now branches on `too_large`: a refused diff gets \"GitHub\n   would not serve this diff, so it counts as BEYOND ONE PASS\", a measured one\n   keeps its wording. Two selftest cases pin both halves, mutation-verified in\n   both directions.\n\n2. The 0-of-N notice said a finding anchors when it cites a line \"the PR\n   actually changed\". `commentable()` records added AND context lines inside a\n   hunk, so \"inside this diff's hunks\" is what is true.\n\n126 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: drop a stray f-prefix and put the spelled line last\n\nCosmetic, from review. The first literal of the `why` expression carried an\n`f` with no placeholder, and the refused-diff message ended with the spelled\ncoverage line and then repeated \"sample\" after it. The suffix now comes last,\nso the message reads reason, consequence, then what to write.\n\nNo behaviour change. 126 green / 0 red.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n* review-pr: cover three branches a mutation sweep found untested\n\nNot from review -- from mutating every logical line this PR adds and checking\nwhich mutations stayed green. Four did. Three were real gaps:\n\n1. The MISSING-COVERAGE reason could claim a measurement that does not exist.\n   This is the same defect review caught in SOFTENED-COVERAGE one commit ago,\n   and the fix there covered only that branch: swapping MISSING's `too_large`\n   reason for \"Step 1 measured the diff\" kept every test green.\n\n2. MISSING-COVERAGE's text field falls back to `[diff-too-large]` when there is\n   no `coverage:` line to name. Dropping the fallback printed an empty field and\n   nothing noticed.\n\n3. `too_large` is guarded by `not want`, so a rules.txt carrying both a real\n   coverage line and the marker compares against the line rather than falling\n   back to the refusal policy. A measurement outranks a policy; nothing pinned\n   that.\n\nThree selftest cases, each mutation-verified.\n\nThe fourth surviving mutation is not a defect: the rules.txt scan is\ncase-sensitive while the card scan is not, which is the right asymmetry --\nstrict about this module's own output, liberal about what the model writes.\nCommented rather than tested, so it does not read as an oversight.\n\n129 green / 0 red, 43 publisher tests.\n\nCo-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: zufayu <8138883+zufayu@users.noreply.github.com>\nCo-authored-by: Claude Opus 5 (1M context) <noreply@anthropic.com>",
          "timestamp": "2026-11-18T04:41:15Z",
          "url": "https://github.com/XiaobingSuper/ATOM/commit/ec17e6f8df7b54d47e9e951651265ab049af39ae"
        },
        "date": 1797152036314,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 request throughput",
            "value": 3136.08,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=564494 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=564494 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=564494 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 p999 latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=564494 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc1 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=564494 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 request throughput",
            "value": 10605.62,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1909011 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 avg latency",
            "value": 1.47,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1909011 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p99 latency",
            "value": 2.53,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1909011 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 p999 latency",
            "value": 3.28,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1909011 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc16 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1909011 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 request throughput",
            "value": 5235.68,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=942422 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=942422 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=942422 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 p999 latency",
            "value": 0.53,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=942422 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc2 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=942422 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 request throughput",
            "value": 8330.93,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1499567 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1499567 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p99 latency",
            "value": 0.72,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1499567 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 p999 latency",
            "value": 0.97,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1499567 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc4 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1499567 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 request throughput",
            "value": 10159.72,
            "unit": "req/s",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1828749 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 avg latency",
            "value": 0.75,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1828749 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p99 latency",
            "value": 1.32,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1828749 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 p999 latency",
            "value": 1.79,
            "unit": "ms",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1828749 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-1p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-1p1d-conc8 router=pd policy=round_robin workers=2 prefill=1 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1828749 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 request throughput",
            "value": 3133.4,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=564012 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=564012 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=564012 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 p999 latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=564012 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc1 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=564012 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 request throughput",
            "value": 10560.22,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1900840 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 avg latency",
            "value": 1.48,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1900840 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p99 latency",
            "value": 2.55,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1900840 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 p999 latency",
            "value": 3.33,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1900840 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc16 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1900840 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 request throughput",
            "value": 5282.15,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=950787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=950787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p99 latency",
            "value": 0.44,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=950787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 p999 latency",
            "value": 0.52,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=950787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc2 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=950787 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 request throughput",
            "value": 8272.92,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1489126 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1489126 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p99 latency",
            "value": 0.74,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1489126 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 p999 latency",
            "value": 1.04,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1489126 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc4 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1489126 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 request throughput",
            "value": 10128.14,
            "unit": "req/s",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1823066 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 avg latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1823066 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p99 latency",
            "value": 1.33,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1823066 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 p999 latency",
            "value": 1.82,
            "unit": "ms",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1823066 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-2p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-2p1d-conc8 router=pd policy=round_robin workers=3 prefill=2 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1823066 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 request throughput",
            "value": 3125.88,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=562659 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 avg latency",
            "value": 0.3,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=562659 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p99 latency",
            "value": 0.34,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=562659 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 p999 latency",
            "value": 0.37,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=562659 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc1 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc1 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=1 duration_seconds=180 request_number=562659 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 request throughput",
            "value": 10629.65,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1913337 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 avg latency",
            "value": 1.47,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1913337 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p99 latency",
            "value": 2.53,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1913337 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 p999 latency",
            "value": 3.25,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1913337 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc16 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc16 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=16 duration_seconds=180 request_number=1913337 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 request throughput",
            "value": 5217.89,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=939220 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 avg latency",
            "value": 0.36,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=939220 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p99 latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=939220 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 p999 latency",
            "value": 0.52,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=939220 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc2 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc2 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=2 duration_seconds=180 request_number=939220 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 request throughput",
            "value": 8297.94,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1493630 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 avg latency",
            "value": 0.45,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1493630 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p99 latency",
            "value": 0.72,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1493630 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 p999 latency",
            "value": 0.96,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1493630 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc4 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc4 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=4 duration_seconds=180 request_number=1493630 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 request throughput",
            "value": 10092.27,
            "unit": "req/s",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1816609 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 avg latency",
            "value": 0.76,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1816609 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p99 latency",
            "value": 1.33,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1816609 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 p999 latency",
            "value": 1.76,
            "unit": "ms",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1816609 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          },
          {
            "name": "Atomesh-Mocker::pd-chat-3p1d-conc8 failed requests",
            "value": 0,
            "unit": "count",
            "extra": "cell=pd-chat-3p1d-conc8 router=pd policy=round_robin workers=4 prefill=3 decode=1 producers=1 consumers=8 duration_seconds=180 request_number=1816609 Run: https://github.com/XiaobingSuper/ATOM/actions/runs/49081763379"
          }
        ]
      }
    ]
  }
}