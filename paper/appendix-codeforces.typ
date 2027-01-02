#import "style.typ": *
#appendix("cf") <app-cf>

#heading(level:2,numbering:none)[Restoring comparisons on a second corpus]

A separate experiment on #link("https://huggingface.co/datasets/open-r1/codeforces")[Open R1 Codeforces] lets us examine the case in which stronger tests can separate candidates. It uses the same 1.7B base model, 383 training questions, 12 epochs, 12 questions per step and four samples per question. Prompts do not append an example. The weak score uses the second of four training tests. Four additional tests are reserved for measurement. The model gets no execution feedback while generating.

We ran four scoring policies from the base weights with seeds 42, 142 and 242. Every policy keeps the weak score unless some program passes all four training tests. When this happens, the *tie policy* changes to four-test scoring only if all four answers pass the weak test. The *mixed policy* changes only when the weak scores already differ. The two other policies switch in neither or both cases. Each policy trains for 383 steps. None uses replay.

#figure(gridtable((1fr,auto,auto,auto,auto,auto),
  ([Questions],[Test criterion],[Tie (%)],[Mixed (%)],[Difference (pp)],[95% interval]),
  (([383 training],[Weak],[79.30],[79.67],[−0.37],[−1.64 to +0.90]),
   ([383 training],[Audit four],[29.23],[24.03],[+5.19],[+3.24 to +7.16]),
   ([383 training],[All eight],[26.80],[20.33],[+6.47],[+4.47 to +8.45]),
   ([80 of these],[All eight],[61.78],[45.09],[+16.69],[+10.27 to +22.96]),
   ([93 reused],[All eight],[19.03],[18.68],[+0.35],[−1.06 to +1.69]),
   ([251 new],[All eight],[12.83],[12.49],[+0.34],[−0.76 to +1.39])),
  fs:9.25pt,
),caption:[#term[Probability of a single sampled program passing.] Each endpoint uses 64 draws per question, or 32 on the 251 new questions. We average over questions and paired training seeds, retaining invalid outputs as failures. Intervals resample questions 20,000 times, or 5,000 under the pre-existing new-question protocol.]) <tab-cf>

The 80 training questions were identified from 32 base-model samples. Each had at least two eight-test passes and two weak passes with a wrong output on a reserved test. On all training questions, switching in neither or both cases gives 19.26% and 28.72% on eight tests. The policies intervene at different frequencies. These differences measure entire policies, with no adjustment for how many groups they change.

The new panel was reserved for this separate experiment after excluding earlier problem pools. The designated eight-test differences are +2.43, −1.10 and −0.30 points. The panel uses randomly selected official tests, with different question and input filters. The data do not establish a transfer gain or equivalence.

#heading(level:2,numbering:none)[Does the selection penalty recur?]

We also built retrospective archives on steps 129–255 of these runs, then applied priority selection to steps 257–383. A match requires the same problem. Each of 127 batches gets two slots. The eight-test priority gap is negative on nine of twelve logs. Means range from −2.79 to −0.62 points across policies. All four question intervals include zero. These logs show a much smaller penalty than CodeContests, and provide no evidence about learning from replay itself.
