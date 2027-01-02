#let supplement-groups = (
  (code: "A", title: "Study design and evaluation", items: (
    ("data", "Data and measurement"),
    ("training", "Training, costs and inference"),
    ("validity", "What does passing a test mean?"),
    ("development", "Stress tests on development questions"),
    ("prior", "Were solutions observed before copying?"),
    ("display", "Do old answers still favor their display?"),
  )),
  (code: "B", title: "What rescoring changes", items: (
    ("controls", "Matched scoring controls"),
    ("current", "Auditing current answers"),
    ("partial", "How far could partial credit go?"),
    ("credit", "Did W generate a solution too?"),
    ("cf", "When a group already has a solution"),
    ("direction", "Who receives the extra advantage?"),
    ("score-step", "Which answers gain in the next update?"),
  )),
  (code: "C", title: "What the archive can supply", items: (
    ("archive", "What changes under selection?"),
    ("screen", "Checking all 420 stored programs"),
    ("screening", "Screening at a fixed replay budget"),
    ("incremental", "Additional passes and the replay lottery"),
  )),
  (code: "D", title: "What the model imitates", items: (
    ("local", "Individual updates from identical states"),
    ("exposure", "Uniform allocation and timing"),
    ("reuse", "Following a program across displays"),
  )),
  (code: "E", title: "Following the same questions", items: (
    ("probes", "Greedy probes on training questions"),
    ("tracked", "Following copied training questions"),
    ("history", "Did a longer history contain a solution?"),
    ("recover-scale", "Can recovered programs handle large inputs?"),
  )),
  (code: "F", title: "Additional attempts", items: (
    ("sampling", "Fresh draws on stalled prompts"),
    ("fresh", "Does removing the example help?"),
    ("missing", "Which failures can the two sources reach?"),
    ("scale", "Testing the rare successes at scale"),
    ("budget", "What do twelve extra draws buy?"),
  )),
)
