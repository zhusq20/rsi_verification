#import "style.typ": *
#appendix("direction") <app-direction>

Passing the full suite entails passing both training examples. On fixed samples the advantage of a full-suite pass therefore cannot fall when the verifier adds the second test. That fact alone would give a misleading impression of the quality of the new signal. We quantify where the coefficient changes go.

#heading(level:2,numbering:none)[An identity for nested binary rewards]

Let $n$ and $m$ count the four answers passing the displayed example and both examples, so $0 <= m <= n <= 4$. When $k$ answers pass a binary check, the advantages of an accepted and a rejected answer are
$ a_+(k) = (1-k/4) / (sqrt(k(4-k)/12) + epsilon), quad a_-(k) = (-k/4) / (sqrt(k(4-k)/12) + epsilon), $
with $epsilon=10^(-6)$. The first decreases strictly over $k=1,2,3,4$ and the second over $k=0,1,2,3$. Write $Delta_i = A_i(b)-A_i(s)$. If $m<n$, each of the $m$ answers still accepted has the same positive change $a_+(m)-a_+(n)$. Each of the $4-n$ answers originally rejected has a less negative coefficient or reaches zero. Only the $n-m$ newly rejected answers can lose advantage. Going from four passes to zero leaves every coefficient unchanged.

Since $sum_i Delta_i=0$, the absolute decreases equal the sum of these two kinds of increases. Among the $m$ accepted programs let $v$ pass all additional checks. Their total increase is $v (a_+(m)-a_+(n))$ when $m>0$, and zero otherwise. This identity also explains our use of separate holdout inputs for ranking in Section 5. A holdout pass need not pass the two training examples.

#figure(gridtable((1fr,auto,auto,auto,auto,auto),
  ([Changed groups],[Groups],[Decrease],[Pass],[Fail],[Less negative]),
  (([Added comparisons],[227],[353.49],[102.81],[250.68],[0.00]),
   ([Removed comparisons],[519],[812.61],[0.00],[0.00],[812.61]),
   ([Reordered winners],[96],[157.77],[19.25],[60.81],[77.71]),
   ([#term[Total]],[842],[1,323.87],[122.06],[311.49],[890.32])),
),caption:[#term[Where the advantage coefficients move on S samples.] Decrease sums absolute downward changes. Pass and Fail split the increases on joint passes by the original suite plus constructed checks. Less negative sums the increases on original rejects. Sums precede the common batch scaling. We verified all 256 possible assignments of four answers to the four categories.]) <tab-redistribution>

Of 598 joint passes with larger positive coefficients, 181 pass the further checks and 417 fail. The former receive 28.15% of the total increase on joint passes, or 9.22% of all redistributed advantage. Removing 28 flagged questions gives 28.62% of the increase on joint passes. Requiring only the original suite gives 32.53%. These fractions depend on the policy. Using the same checks on W, R and T samples gives 44.03%, 34.46% and 31.95%. The answers come from different trajectories.

The identity describes the coefficients multiplying response gradients. Programs with the same advantage can have very different gradients. Their effects interact through shared weights, clipping and the optimizer. Adding up changes in advantage cannot establish which program the next update favors.
