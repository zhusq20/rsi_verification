#import "style.typ": *
#heading(numbering:none)[Guide to the supporting evidence] <app-guide>

The study uses three different units. A *question* can appear with either of two examples. A *prompt* fixes one of those displays. A *visit* is one occurrence of a prompt in training with four sampled answers. Each 100-step continuation contains 400 questions, 800 prompts and 3,200 visits. The development panels use different questions.

#let section(g) = block(width: 100%, above: 0pt, below: 6pt)[
  #set par(justify:false, leading:0.32em)
  #set text(size:10.1pt)
  #text(font:sans,size:9.5pt,weight:"bold",fill:accent)[#g.code #h(3pt) #g.title]
  #v(4pt)
  #line(length:100%,stroke:0.6pt+linecolor)
  #v(0.5pt)
  #for s in g.items {
    let info = supplement-info(s.first())
    block(width:100%, above:5.6pt, below:5.6pt)[
      #link(info.dest)[
        #grid(columns:(auto,1fr,auto), column-gutter:7pt,
          text(size:8.7pt,font:sans)[#info.code],
          text(fill:ink)[#info.title],
          text(size:8.7pt,font:sans,fill:gray)[#context counter(page).at(info.dest).first()])
      ]
    ]
  }
]
#v(8pt)
#grid(columns:(1fr,1fr),column-gutter:21pt,row-gutter:14pt,
   ..supplement-groups.map(section))
#v(8pt)
#heading(level:2,numbering:none)[What each result can establish]

#figure(gridtable((0.34fr,1fr),
  ([Evidence],[Scope]),
  (([Training comparison],[A four-answer group can have unequal scores even if the preferred program fails further checks.]),
   ([Copying],[The two-display intervention identifies fixed outputs tied to examples. It cannot infer intent.]),
   ([Greedy success],[A single answer passes a finite test suite. We report additional and constructed checks separately.]),
   ([Transfer],[The designated comparison uses 214 complete development prompts. Other diagnostics are exploratory.])),
   alignments:(left,left),dy:4.2pt,
))
#small[The replay pilot and the four scoring controls all start from the displayed-only model at step 300. The earlier intervention from step 200 and the independent Codeforces experiment have their own baselines. Select an entry above to go to its evidence.]
