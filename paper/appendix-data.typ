#import "style.typ": *
#appendix("data") <app-data>
#heading(level:2,numbering:none)[Which examples does the model see?]

The training pool comes from the #link("https://huggingface.co/datasets/Gen-Verse/CodeContests_train/tree/1a6ba43060a633502ebaa0199e60937a46076c2d/train")[CURE training release]. From 496 candidates we retained 460 after additional screening for decimal, ambiguous or exposed outputs and possible input leakage, then sampled 400. Each has two public examples with different inputs and different outputs. We remove the original example section and append a single example. The instruction asks for complete Python 3 code using standard input and output in one code block. No test outcomes or reference programs enter the prompt.

The 214 complete prompts come from the #link("https://huggingface.co/datasets/Gen-Verse/CodeContests/tree/e06e6e140899dddc8ef841255db0b050b6da27d6/test")[CURE test release]. The 256 supplemental prompts were sampled separately from unused questions after excluding training, pilot and original evaluation families. We give the model all locally supplied public examples for these measures. All 870 questions match unique descriptions in the training split of the #link("https://huggingface.co/datasets/deepmind/code_contests/tree/802411c3010cb00d1b05bad57ca77365a3c699d6")[upstream CodeContests release]. The development splits measure transfer beyond our updates. Prior exposure in pretraining remains possible.

#heading(level:2,numbering:none)[What do the tests establish?]

The #link("https://github.com/google-deepmind/code_contests/blob/main/contest_problem.proto")[upstream schema] separates public, private and automatically generated cases. We match descriptions after normalizing whitespace. For inputs we retain leading and internal whitespace, removing only final line breaks. Indentation encodes ancestry in one task. All 8,699 additional input–output pairs in the original suites match generated tests. One original question has nine, the others ten. Generated cases may violate constraints. A single expected string can also penalize a valid alternative.

#figure(gridtable((1fr,auto,auto,auto,auto),
  ([Question set],[Questions],[Original extra],[New generated],[New private]),
  (([Training],[400],[4,000],[35,522],[0]),
   ([Original development],[214],[2,139],[18,790],[65]),
   ([Supplemental development],[256],[2,560],[22,882],[73])),
),caption:[#term[Distinct test sources.] New inputs exclude the prompt's public and previously graded inputs. The 138 new private cases cover 26 original and 44 supplemental questions. The expanded suite adds every new case to the original suite. It is a post hoc stress test.]) <tab-newcases>

Each test runs in a fresh restricted interpreter without network access. Time limits are two seconds of CPU and four seconds of wall time, with 512 MiB of address space. We compare output after splitting on whitespace. Invalid, missing, truncated, timed-out and erroneous answers fail. We may stop at the first failure when only the conjunction matters.

#heading(level:2,numbering:none)[Public data checks]

The local and upstream public pairs agree after whitespace normalization on 754 questions. On 113 more, removing a trailing SAMPLE label from upstream inputs reconciles the two. On three, local examples form a proper subset. A narrow inspection found malformed grid dimensions on six training questions. We also screened for multiple-output instructions and possible numerical tolerance requirements. These flags are imperfect. Excluding flagged questions and reallocating both slots changes the targeted versus uniform gap on fixed A from −27.48 to −28.16 points. No flags affected training or the original evaluation.

#heading(level:2,numbering:none)[What counts as a fixed answer?]

For each qualifying pair we inspect literal print calls and branches that recognize the example. Where applicable we replace the fixed output or disable the branch and rerun the code. We reuse identical evidence across checkpoints. New ambiguous pairs are reviewed by an AI assistant with arm and seed labels hidden. There was no independent human adjudication. Unresolved pairs stay separate and remain in the denominator. This screen misses one-sided behavior, other shortcuts and attempts that do not compile.
