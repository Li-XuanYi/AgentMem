# How many rejected memories buy exact hindsight?

A long task ends before its questions, evidence labels and rewards arrive. A single replay of an earlier decision may be impossible because the original observations have been discarded. We want a byte-bounded memory which can answer many counterfactual questions from its final bytes. Each question can have any deterministic reader and reward on the reconstructed archive. The reward evaluator is available at feedback time. Only the observation sequence stays fixed. No claim about how changing an action changes the environment.

## A. A price for retrospective credit

Each record has immutable priority with stable tie breaking and a serialized size in tier j, the smallest fitting ceiling among increasing t[1..L]. Use m[j] slots of size t[j]. A smaller record can borrow any larger slot. Greedily scan in priority order and take a record iff all suffix counts of chosen tiers remain within the corresponding suffix counts of slots. Ignore permanently oversized records. Winners B form the visible memory. This is standard matroid choice.

At each boundary retain B and the first b[j] rejected records of each tier j. At feedback, reconstruct the exact winners under any member of a predeclared family of alternate slot counts m' and removals D of individual earlier observations. For a given intervention set b[j] to the maximum of zero and

    sum over k in [a,h) of (m'[k] - m[k] + number of removed tier k records)

over all intervals a <= j < h <= L+1. Take maxima across interventions. We conjecture this suffices at every prefix. An arriving record in tier j is rejected when its higher priority predecessors' maximum suffix overload at a <= j reaches the maximum at h > j (include the empty suffix). Each further same-tier rejection is deeper by at least one. Removing predecessors and changing capacities can close this gap by at most b[j]. Can the reduced summary itself be updated online? Original rejects persist and an old reject outside the first b[j] cannot move up. A sharper implementation might keep the union of all requested archives.

In particular, one extra record per tier should suffice for deleting any one observation OR for any simultaneous slot transfers whose net positive change on **every interval** is at most one, even many transfers at once. For arbitrary independent payloads and at least one slot of each tier, the worst-case extra payload for all single deletions should be exactly sum(t), witnessed by filling every slot exactly and arranging one different replacement at each tier. Count all bytes, including reserves. Test the bound and where it fails. Compare true held-out deletion credit with just erasing a winner from B, two full bases, disjoint size bins, uniform slots, ordinary byte packing and full replay. Count harm as well as help and the normal retrieval lost by reserving bytes.

## B. Learn the size distribution of future memories from one pass

Use A's same reserve for many hindsight changes of the shape. Freeze immutable priorities. On previous conversations only, let delayed questions vote by actual changes in complete evidence coverage, considering all feasible single-slot relocations and multiple simultaneous relocations with interval excess at most one. Learn a common shape by maximizing macro success with deterministic ties favoring the starting layout. No more raw histories or hidden full index. Deploy the selected shape on new conversations, maintaining the same reserve. Compare against unadapted slots, simple size histograms, independent bins, an identical offline sweep, and an unrestricted byte packer with the same priorities. If all single relocations fail can several succeed together? Report how much capacity and search range the certificate costs. No assumption that path stability guarantees task quality.

## C. Learn which winners were worth displacing another record for

With A's certificate compute signed late credit for each winner x against the actual successor y if x had never arrived. Use identical reader and feedback on B and B-x+y. If y exists, train on features f(x)-f(y), otherwise f(x). Fit a residual added to the original frozen linear priority using only old dialogues. Test whether learning from omissions alone, removal without the replacement, shuffled replacements, or simple citation frequency gives the same decisions or better outcomes. Use the same stored features and capacity for these controls. Also deploy the learned score with unrestricted byte packing to separate credit learning from the architecture. This is a single update learned from a fixed logger. It cannot reconstruct a stream under arbitrary new priorities.

## Empirical target

Use LoCoMo leave-one-conversation-out with a frozen speaker-aware dense reader. Require all cited turns in the top five, report author recall as well. A task receives dialogue sessions once and sees no queries while writing. No test-time adaptation on future information. Count fitted state, visible and invisible records and metadata in 16 KiB, with smaller and larger budgets as diagnostics. Compare at matched total memory. Exclude shared frozen encoders and scratch space within a session. Separate exactness, number of consequential counterfactuals, and real evidence retrieval. The benchmark has appeared in prior exploration. No answer-generation claim.
