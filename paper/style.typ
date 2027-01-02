#let ink = rgb("#152d40")
#let gray = rgb("#456176")
#let accent = rgb("#006e65")
#let linecolor = rgb("#bdcdd4")
#let wash = rgb("#edf5f4")
#let sans = "DejaVu Sans"
#let serif = "Libertinus Serif"
#let full-title = "Beyond Stricter Verification: Restoring Learning Signals under Reward Hacking"
#let typeset(body) = {
  set document(title: full-title, keywords: ("reward hacking", "GRPO", "code generation", "self-imitation"))
  set page(
    paper: "us-letter", margin: (x: 1.025in, top: 0.82in, bottom: 0.79in),
    header-ascent: 25%, footer-descent: 28%,
    header: context if counter(page).get().first() > 1 {
      set text(font: sans, size: 7.4pt, fill: gray)
      [#text(weight: "bold")[Beyond Stricter Verification] #h(1fr) Restoring Learning Signals under Reward Hacking]
      v(-3pt)
      line(length: 100%, stroke: 0.55pt + linecolor)
    },
    footer: context {
      set text(font: sans, size: 7.4pt, fill: gray)
      [Research manuscript  #h(0.45em) / #h(0.45em) December 2026 #h(1fr) #if counter(page).get().first() == counter(page).at(<app-guide>).first() { link(<main-opening>)[Main text] } else { link(<app-guide>)[Guide to appendices] } #h(14pt) #counter(page).display("1") #h(2pt) / #h(2pt) #counter(page).final().first()]
    },
  )
  set text(font: serif, size: 11.3pt, lang: "en", fill: ink, hyphenate: true, kerning: true)
  set par(justify: true, leading: 0.51em, spacing: 0.83em)
  set heading(numbering: "1.1", outlined: true)
  show heading.where(level: 1): set text(font: sans, size: 14pt, weight: "bold", fill: ink, hyphenate: false, tracking: -0.02em)
  show heading.where(level: 1): set block(above: 1.1em, below: 0.75em)
  show heading.where(level: 2): set text(font: sans, size: 10.4pt, weight: "bold", fill: accent, hyphenate: false)
  show heading.where(level: 2): set block(above: 1em, below: 0.5em)
  show heading: set par(justify: false)
  show raw: set text(size: 0.88em, fill: ink)
  show link: set text(fill: accent)
  show cite: set text(fill: accent)
  show figure: set block(above: 1.1em, below: 1.1em)
  show figure: set align(center)
  set figure(gap: 6.5pt)
  show figure.caption: set text(size: 9.8pt, fill: gray)
  show figure.caption: set par(justify: false, leading: 0.42em)
  show figure.caption: it => align(left)[#text(weight: "bold", fill: ink)[#it.supplement #it.counter.display(it.numbering).] #it.body]
  set math.equation(numbering: none)
  set list(indent: 0pt, body-indent: 0.64em, spacing: 0.65em, marker: text(fill: accent)[•])
  body
}
#let title-block() = {
  align(center)[
    #set text(font: serif, weight: "bold", fill: ink, size: 23.5pt, hyphenate: false)
    #set par(leading: 0.26em)
    Beyond Stricter Verification: \
    #text(size: 20.5pt)[Restoring Learning Signals under Reward Hacking]
  ]
  v(2pt)
}
#let abstract(body) = block(width: 100%, inset: (x: 13pt, y: 9pt), fill: wash, stroke: (left: 2.2pt + accent))[
  #set text(size: 10.65pt)
  #set par(leading: 0.48em)
  #text(font: sans, size: 8.8pt, weight: "bold", fill: accent, tracking: 0.04em)[ABSTRACT] #h(4pt)
  #body
]
#let term(body) = text(weight: "bold", fill: ink)[#body]
#let small(body) = block[
  #set text(size: 9.8pt, fill: gray)
  #set par(leading: 0.43em)
  #body
]
#let gridtable(columns,head,values,alignments: auto,fs: 9.4pt,dy: 4.1pt) = {
  set text(size: fs, font: serif, number-type: "lining", number-width: "tabular", hyphenate: false)
  set par(justify: false, leading: 0.3em)
  let alignment = if alignments == auto { (x,y)=>if x==0 { left } else { right } } else {alignments}
  table(
    columns: columns,
    align: alignment,
    inset: (x: 4.8pt, y: dy),
    stroke: none, fill: (x,y)=>if y==0 {wash},
    table.hline(stroke: 0.75pt + accent),
    table.header(..head.map(h=>text(weight: "bold", fill: ink)[#h])),
    table.hline(stroke: 0.45pt + linecolor),
    ..values.flatten(),
    table.hline(stroke: 0.6pt + gray),
  )
}
#let chart(name,desc,caption) = figure(
  image("figures/" + name + ".pdf",width:100%,alt:desc),
  caption:caption,
)

#import "appendix-map.typ": supplement-groups
#let supplement-info(id) = {
  for g in supplement-groups {
    for (i, item) in g.items.enumerate() {
      if item.first() == id {
        return (code: g.code + "." + str(i + 1), title: item.at(1), dest: label("app-" + id))
      }
    }
  }
  panic("Missing appendix " + id)
}
#let appendix(id) = {
  let info = supplement-info(id)
  heading(numbering: none)[Appendix #info.code #h(4pt) · #h(4pt) #info.title]
}
#let app(id) = {
  let info = supplement-info(id)
  link(info.dest)[Appendix~#info.code]
}
#let apps(a, b) = {
  let x = supplement-info(a)
  let y = supplement-info(b)
  [Appendices #link(x.dest)[#x.code] and #link(y.dest)[#y.code]]
}
