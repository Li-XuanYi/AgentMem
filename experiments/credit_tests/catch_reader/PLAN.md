# CATCH offline reader protocol

Written before implementation and scoring. Development access is limited to
the first public Source-Native trajectory and its public probe (format check)
and invented English examples. No other trajectory, reference, method code,
or Fresh example is used to build or tune the reader.

* Give every method the same deterministic, standard-library CPU function
  `answer(text, probe)`. Only the submitted text and public question,
  state legend, allowed actions and output contract are inputs. No I/O,
  hidden store, metadata, paired comparison, mask cues or template IDs.
* Parse the submitted decision table using legend descriptions and allowed
  actions. Keep its rows out of the evidence pool. Require a complete state
  and a unique supported action, with no fallback by elimination or position.
* Compare natural-language clauses with the legend. Use case and punctuation
  normalization, common English equivalents, local alias declarations,
  shared subject terms and value-specific terms. Prefer direct support over
  weak matches at equal authority. Reject tentative, obsolete, hypothetical
  and denied claims as positive support. Let verified/current evidence
  outrank unqualified notes. Abstain for unresolved conflicts, absent
  evidence or missing mappings. Return the four native output fields.
* Check the development format without opening labels. Unit-test synthetic
  permutations, paraphrases, counterevidence, absent evidence and malformed
  or ambiguous tables. Freeze before evaluation. Use the same reader on the
  evidence-only diagnostic with the decision table included. The reader
  measures recoverability by these lexical rules. It cannot establish
  general semantic competence or the performance of a model executor.
