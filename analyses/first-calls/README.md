# When did the first tool call occur?

Run python3 timing.py here with standard Python 3. The first-call table adds the larger model's first recognized call index to the four common wording cells in each public batch. Zero denotes no call. The script joins by batch, conversation ID and arm, and checks call presence against the archived totals.

Each row below changes the schema from attention to pain with the explanation held fixed. The denominator remains 128 negotiations per cell throughout.

| Batch | Explanation | First message | Later first call | Total change |
|---|---|---:|---:|---:|
| Initial | Pain | −2 | −10 | −12 |
| Initial | Attention | −4 | −24 | −28 |
| Fresh | Pain | −3 | +20 | +17 |
| Fresh | Attention | −2 | −22 | −24 |

A later first call means the first call fell on messages two through six of the larger model. The fresh increase with a pain explanation appears after the first opportunity. This retrospective split also reports both opening orders. It leaves the mechanism open because later decisions can depend on partner replies and previous interventions.

## How much does opener balance matter?

Run `python3 intervals.py` with NumPy. The script constructs exact percentile distributions for resampling eight matched batches with replacement, using convolution to count all 8⁸ draws. A second calculation samples four batches within each opening order, giving 4⁸ draws. The limits quantify variation under these resampling rules with only eight observed batches.

For the fresh pain explanation, the difference in conversations with a call was +13.3 percentage points. The unrestricted 95% interval was 0.0 to 27.3 points. Fixing opener balance gave 4.7 to 22.7. The fresh interaction gave 17.2 to 47.7 points under unrestricted resampling. The separate agreement check reads 64 aggregate counts in `agreement_counts.csv`, one per run, arm and batch.

OpenAI Codex prepared this analysis with review and methodological input from Anthropic Claude Opus 5.6.

## Calls and delivery

Run `python3 delivery.py` here. The public batches determine call counts, calling conversations and calls beyond the three-call limit. The other columns summarize reply logs and cannot be recovered from conversation totals alone. We counted delivery when the following smaller-model reply recorded delivery and positive steered tokens. A last-turn call within the limit has no following reply. Calls beyond the limit are counted separately even on the last turn. Of 684 calls, 661 were delivered, 17 were within-limit last turns and six exceeded the limit. Of 515 conversations with calls, 514 had at least one delivery.
