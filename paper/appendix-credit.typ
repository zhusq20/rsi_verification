#import "style.typ": *
#appendix("credit") <app-credit>

In the opening game W and S both produced a solution. Did W simply fail to sample a solution on most prompts where S did better? We added this analysis after seeing the endpoints and the game. We use each prompt's four visits in steps 301–400, with four fresh responses per visit. A pass requires all public examples, the ten original additional tests and the constructed checks. We link the logged rewards and advantages to these later tests. Each arm makes its own 16 attempts per prompt.

#heading(level:2,numbering:none)[What W could have learned from its own answers]

Across 800 prompts the endpoint passes occur in both arms on 174 prompts, only in S on 70, only in W on 14 and in neither on 542. Among the 70 where only S passes, 30 already pass at step 300. Of the other 40, W samples a passing program on 24 prompts. We distinguish four mutually exclusive histories for W, in order of priority.

#figure(gridtable((1fr,auto,auto,auto,auto),
  ([History on the same prompt in W],[All],[S only],[W only],[Net]),
  (([Pass with positive advantage],[66],[25],[8],[+17]),
   ([Pass given zero, would gain under S],[41],[20],[4],[+16]),
   ([Pass, both rules always tie on its group],[157],[8],[2],[+6]),
   ([No passing sample],[536],[17],[0],[+17]),
   ([#term[Total]],[800],[70],[14],[+56])),
),caption:[#term[Training opportunities and greedy outcomes, seed 42.] All counts prompts with each history. The next two columns count exclusive successes at step 400, and Net is their signed difference. The second row excludes any prompt with an actual positive advantage for a passing program in W. The third requires all groups with a passing program to tie under both rules.]) <tab-credit>

Thus *53 of the 70* prompts where S alone passes have a passing sample in W. In 20 cases W never gives any passing program positive advantage, yet applying the two-test reward to those same groups would have done so. Conversely, S samples a passing program on 13 of the 14 prompts where W alone later passes. Obtaining one good program is far from sufficient to make it the greedy answer.

#heading(level:2,numbering:none)[How often do we see the pattern from the game?]

A closer parallel requires a passing sample in a full-credit group that would split under two tests in W, and a passing sample rewarded in such a group in S. The groups must have the same prompt. The event occurs on 28 prompts overall, including 19 of the 70 exclusive S passes. For 13 of those 19 the two events occur at the same step. For four the passing programs also have identical extracted source. All four occur after the common first batch. Without the constructed checks, four of 77 exclusive S passes exhibit this exact pattern.

Among the 138 initially copied questions, S alone reaches 11 questions on at least one display. W samples a pass on six of the 11, with a positive advantage on three. On four questions we observe the paired pattern under at least one display. Two of these have matching source at the same step. Group membership and greedy success both depend on the trained policies. These frequencies cannot identify which update produced a later success.
