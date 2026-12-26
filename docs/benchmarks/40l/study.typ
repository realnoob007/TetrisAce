#import "figures.typ": *
#let title = "Learning and Planning for High-Speed Tetris"
#let subtitle = "An Empirical Study of Neural Evaluation, Search, and Real-Time Control"
#let author = "Yintong Chen"
#set document(title:title + " — " + subtitle,author:author,date:none)
#set page(paper:"a4",margin:(x:25mm,top:25mm,bottom:23mm),
  header:context if counter(page).get().first()>1 {
    set text(size:8.6pt,fill:ink)
    [#author #h(1fr) #title]
    v(3pt)
    line(length:100%,stroke:0.4pt+ink)
  },
  footer:context align(center,text(size:9.3pt,counter(page).display()))
)
#set text(font:"Libertinus Serif",
  size:11pt,lang:"en",fill:rgb("#12171c"))
#set par(justify:true,leading:0.51em,spacing:0.7em)
#set heading(numbering:"1.1")
#set math.equation(numbering:"(1)")
#set figure(gap:7pt)
#show heading.where(level:1): set text(size:14pt,weight:"bold")
#show heading.where(level:2): set text(size:11.4pt,weight:"bold")
#show heading: set block(above:1.25em,below:0.7em)
#show figure.where(kind:table): set figure.caption(position:top)
#show figure.caption: set text(size:9.4pt)
#show figure.caption: set par(justify:false,leading:0.46em)
#show figure.caption: set align(left)
#show figure: set block(above:1.15em,below:1.15em)
#show link: set text(fill:blue)
#show ref: set text(fill:blue)
#align(center)[
  #text(size:9pt,weight:"bold",tracking:0.6pt)[RESEARCH REPORT #h(0.6em) · #h(0.6em) TETRISACE]
  #v(9pt)
  #set par(leading:0.58em)
  #text(size:20pt,weight:"bold",title)
  #v(5pt)
  #text(size:13pt,style:"italic",subtitle)
  #v(8pt)
  #text(size:12pt,author)
  #v(3pt)
  #text(size:9.2pt,style:"normal")[Independent research · Technical manuscript · Not peer reviewed]
]
#v(5pt)
#align(center,text(weight:"bold",size:11pt,"Abstract"))
#block(inset:(x:12pt))[
  #set text(size:10.1pt)
  Completion time in a falling-block sprint depends on both the placements selected and the schedule used to issue inputs. We study these contributions in a deterministic 30 Hz simulator using matched piece streams, RGB observations and post-lock verification. Across the original study and supplementary evaluations we analyze 5,597 distinct solo trials on 616 streams. Scoring the current piece and two previews reduced median paired completion time by 1.200 s relative to scoring the current piece alone (95% bootstrap interval −1.400 to −0.833 s, 99 complete pairs). Increasing a single sampled horizon from seven to fourteen preserved the full board sequence on 79 of 100 streams. Scheduling a shift and a rotation together while confirming alignment before dropping saved 1.800 s on both main and held-out streams. Committing the drop earlier reduced time further but introduced verification failures under input loss. A neural evaluator reduced teacher-score error. On 200 additional streams, mean times across five frozen neural policies differed from a matched linear fit by a median −0.053 s (−0.140 to +0.033). The clearest gains arose from visible preview and input scheduling within this simulator.

  *Keywords* #h(0.4em) sequential decision making, beam search, supervised distillation, paired evaluation
]

= Introduction

An agent in a 40-line sprint must clear a fixed number of rows quickly. A policy that clears the target with fewer pieces may still finish later if each placement requires more input ticks. Conversely, two controllers can realize identical board sequences at different speeds. This distinction makes sprint time a useful endpoint for studying the coupling between search and control.

Work on Tetris has examined feature design, optimization of policies and approximate dynamic programming @algorta @gabillon. A fixed-target sprint adds a cost for producing the required sequence of actions. Consider a final movement immediately followed by a hard drop. Waiting for another frame permits verification. Combining the commands saves a tick but makes the action irreversible if the movement fails. A study of the scoring function alone would miss this trade-off.

We ask how much of the observed time difference comes from preview, learned evaluation or input scheduling, and whether the differences persist on new streams and under faults. We pair conditions at the level of the random piece stream. This design lets us separate a change in the selected route from a change in the time required to follow it. We further examine why an improvement on a supervised learning objective can fail to translate into faster play.

= Related work

*Policy evaluation and distillation.* Gabillon et al. studied the distinction between learning policies and fitting value functions in Tetris @gabillon. Policy distillation transfers behavior from a teacher to a student @distil. Here, the student regresses a scalar score for each candidate placement using handcrafted features. The teacher performs a bounded search, and the deployment policy searches again. No policy-gradient or reinforcement-learning update is applied in this study.

*Experimental reliability.* Henderson et al. discuss sensitivity to experimental choices @henderson. Agarwal et al. advocate interval estimates and robust aggregation @agarwal. We distinguish training seeds from evaluation streams and use trimmed paired differences as a sensitivity measure. This is a single-task adaptation of their evaluation principles. Stable-Baselines3 and CleanRL provide precedents for tested implementations and inspectable experimental settings @sb3 @cleanrl. We follow the measurement practice of specifying the timing boundary alongside the hardware, as in the Detectron2 model comparison tables @d2.

= Task and methods
== Observation, action and endpoint

The local Arena generates independent seven-piece bags, each a permutation of the seven piece types. The visible well has 20 rows and 10 columns. The policy receives a 64 × 64 RGB array. It estimates occupancy and the moving piece from the highest connected component and decodes two of the three rendered previews. A signature of the settled well, active piece type and two previews tracks changes of piece in every arm. The evaluator reads the internal counters and post-lock boards. Only the explicitly privileged comparisons receive the true extended queue.

The agent issues a key mask every tick. A press is a rising edge of a key bit. Gravity advances one row every 15 ticks and the normal lock delay is 15 ticks. We enumerate straight vertical drops from distinct orientations and columns. We exclude HOLD and lateral tucks. For policy $a$ on stream $i$, let $L_(i a)(k)$ denote the number of lines cleared by tick $k$. We define completion time on successful runs as

$ T_(i a) = frac(1,30) min { k in {1, ..., 2700} : L_(i a)(k) >= 40 }. $ <eq-time>

If the target is never reached, we distinguish top-out from timeout. The cap is 90 s. This logical clock advances only when the simulator steps. Section 5 reports separately paced wall times.

== Receding-horizon search and information sets

For a legal placement $u$ on board $s$, the feature vector $phi(s,u)$ contains the number of cleared lines, negated holes, negated total height, negated sum of adjacent height differences in absolute value, negated maximum height and bottom-row occupancy. The historical linear evaluator is $r(s,u) = w^top phi(s,u)$. For horizon $H$, the planner approximately maximizes

$ J_H = sum_(j=0)^(H-1) gamma^j f(phi(s_j,u_j)), quad gamma = 0.75. $ <eq-beam>

At each depth we retain the five best partial paths under the cumulative score, breaking ties by stable enumeration order. Only the first placement is executed. D1 scores the current piece, D3 also scores the two decoded previews. Horizon counts include the active piece. Width and discount are held fixed, so the computational cost increases with depth.

For $H in {5,7,14}$, the sampled policy completes the current bag from its unused pieces and shuffles subsequent bags. The observed history and decoded previews seed a single deterministic continuation, so horizons starting from the same history share prefixes. The exact policy copies the simulator's queue and generator state to reveal $H - 1$ upcoming pieces. It measures the value of additional information for this search. It provides no guarantee of optimality.

== Matched linear and neural estimators

The training teacher constructs a separate beam for every legal root. For each root it retains the three highest immediate scores at the second step and searches all legal third steps under each survivor. Let $B_3(u_0)$ denote the retained second moves. The target before calibration is

$ y(u_0) = r_0 + gamma max_(u_1 in B_3(u_0)) (r_1 + gamma max_(u_2) r_2). $ <eq-teacher>

Roots without a complete continuation are excluded. A positive affine map matches the mean and standard deviation of these targets to those of the historical immediate scores on training candidates. We fit an ordinary least squares model with intercept (OLS) and a multilayer perceptron (MLP) to the same labels. The MLP has layer sizes 6, 24, 12 and 1, two ReLU activations and 481 parameters. We standardize inputs and labels using the training data. Adam minimizes squared error for 20 epochs with a batch size of 1,024 and learning rate 0.003. Training uses CPU float64 arithmetic.

Training uses 238,631 candidates from 10,304 positions on 96 streams. To diversify training states, the generator takes the third-ranked root every eighth turn when available. Validation follows the teacher greedily on 24 separate streams (2,471 positions, 57,186 candidates). Training uses direct board access. Evaluation runs each scorer at every level of D3 search on decoded observations. A hybrid arm takes the unweighted mean of the MLP and historical scores.


== Input schedules and fault model

The *serial* controller sends at most one command per tick. The *parallel* controller may combine a horizontal tap with a rotation. It drops only after a frame confirms alignment. The *batched* controller may include a hard drop in the final adjustment tick when the top four rows are unoccupied. Arena applies a horizontal command, then a rotation and finally a hard drop. All three schedules share the same D3 landing planner.

After a lock, verification fails if no plan is available or if the predicted and realized visible occupancy differ in any of 200 cells after line removal. This criterion can miss a wrong move that produces the same occupancy. For whole-game comparisons we separately hash the sequence of full colored boards, including hidden rows, after every lock. Identical hashes indicate agreement of the recorded boards independent of elapsed time.

The periodic perturbation blacks out every 37th frame and removes every 31st horizontal command. Additional arms isolate the two perturbations. In a follow-up, movement and rotation commands have separate pseudorandom loss streams, with probabilities of 1% or 3% per attempt. A given stream pairs the ordinal attempts of a command type across policies. Those attempts can occur at different times or on different pieces. Hard-drop commands always arrive.

= Experimental design and analysis

We distinguish a stream, the random seed used to generate a sequence of bags, from a trial, one run under a specified condition. The original study contained 3,797 solo trials on 416 streams, including component and paced timing runs. Five supervised fits were later evaluated on the original 100 held-out streams. One fit reproduced the archived 100 rows, contributing no new observations. A final replication used 200 additional streams. @schedule lists the resulting 5,597 solo trials. A separate paired duel experiment contributes 64 additional seeds.

#figure(kind: table, caption:[Evaluation schedule. The first row reuses D3 across three ablations. The two timing blocks overlap by thirteen streams.])[
  #tab((1fr,auto,auto,auto),
    ("Block","Seeds","Conditions","Trials"),
    (
      ("Search, scoring, control","620000–620099","18","1,800"),
      ("Held-out streams","630000–630099","8","800"),
      ("Prefilled boards","631000–631099","3","300"),
      ("Component timing","650000–650012","13","169"),
      ("Paced execution","650000–650015","8","128"),
      ("Random loss","660000–660099","6","600"),
      ("Additional training seeds","630000–630099","4","400"),
      ("Independent replication","670000–670199","7","1,400"),
    ))
] <schedule>

== Paired estimands and uncertainty

For conditions $a$ and $b$, let $C_(a b)$ be the set of streams completed under both. The primary descriptive contrast is

$ hat(Delta)_(a b) = op("median")_(i in C_(a b)) (T_(i a) - T_(i b)). $ <eq-delta>

Negative values favor $a$. To test sensitivity to failure, we substitute 90 s for unfinished runs and include all streams. As a second check we sort the paired differences, remove $floor(n/4)$ values from each tail and average the remainder. This trimmed mean is applied to paired differences within one task. We construct pointwise 95% intervals from the 2.5th and 97.5th percentiles of 10,000 bootstrap resamples of whole streams. Within-run locks remain together.

Eight time contrasts and three fault contrasts form one exploratory family chosen after the initial analysis. Two-sided exact sign tests compare faster versus slower outcomes among non-ties. They do not test the magnitude of the median or trimmed mean. For a binary event of at least one failed check per run, we apply the exact conditional McNemar test to discordant pairs @mcnemar. We adjust these eleven $p$-values using Holm's method @holm. The intervals are unadjusted. Other exploratory comparisons carry no multiplicity-controlled claims.

== Training randomness and independent replication

Five training seeds (618000–618004) jointly vary weight initialization and mini-batch order, with training and validation data fixed. The original 100 held-out streams had already been examined. We subsequently fixed both references, all five models, the new stream range and the analysis in a local protocol with a recorded digest before running the additional 1,400 trials. This provides a record of the plan without public preregistration.

For each new stream we average the five separate neural completion times, then subtract the reference time, with failures capped at 90 s. We summarize the 200 differences by their median. This measures average performance across the five fits. No predictions or actions are combined during play. The primary reference is matched-label OLS, the secondary reference is historical D3. Holm adjustment applies separately to these two sign tests. The intervals condition on the five fits and quantify stream uncertainty only.

= Results
== Value of preview and search horizon

Of the 5,597 solo trials, 5,595 finished and two topped out. No run timed out. In the main sample, D3 was faster than D1 on 80 of 99 completed pairs and slower on 19. The paired median was −1.200 s (95% interval −1.400 to −0.833). Assigning 90 s to the D1 failure left the median unchanged. Median placements fell from 108 to 103. The effect persisted on 100 held-out streams (−0.950 s, −1.234 to −0.800). @effects compares changes across samples.

#figure(forest(),caption:[Median within-stream time differences with pointwise 95% bootstrap intervals. The vertical line denotes zero. The parallel controller confirms alignment before dropping.]) <effects>

#figure(kind:table,caption:[Search horizon. Time is the median among finishers in seconds. Changes are medians of paired differences relative to D3. Exact arms have privileged access.])[
  #tab((1fr,auto,auto,auto,auto),
    ("Planner","Finished","Time","Change","95% interval"),
    (("D1","d1"),("D3","d3"),("Sampled 5","sample5"),("Sampled 7","sample7"),("Sampled 14","sample14"),
    ("Exact 5","exact5"),("Exact 7","exact7"),("Exact 14","exact14")).map(pair=>{
      let k=pair.last()
      let arm=data.main.arms.at(k)
      let e=data.main.pairs.at(k+"-d3",default:none)
      (pair.first(),str(arm.finish)+"/100",num(arm.seconds),if e==none {"—"} else {dur(e.delta)},if e==none {"—"} else {ci(e.interval)})
    }))
] <horizons>

At depth fourteen, revealing the true queue reduced time by a median 0.200 s relative to sampling (−0.267 to −0.067). Extending seven to fourteen plies had a smaller effect. With true futures the speed counts were 6 faster, 86 tied and 8 slower. With sampled futures these counts were 9, 80 and 11. Complete board trajectories matched for 85 and 79 streams, respectively. The central mass of exact ties produces a zero-width median interval and does not establish equivalence. @horizons separates the information sets.

== Supervised fit and decision quality

On 57,186 validation candidates the original MLP reduced root-mean-square error by 3.4% relative to OLS, yet matched four fewer teacher optima. Its mean regret, the calibrated score lost by selecting the estimated top move, was slightly lower. A candidate contributes once to regression error, whereas a board contributes once to regret. The distinction matters when most candidate placements are poor.

#figure(kind:table,caption:[Validation with the original fit (618000) and D3 sprint times. The hybrid was evaluated only in rollouts. Regret and matches use 2,471 positions.])[
  #let met=json("network.json").metrics
  #tab((1fr,auto,auto,auto,auto,auto),
    ("Evaluator","RMSE","Matches","Regret","Main (s)","Holdout (s)"),
    (("Historical","linear","d3"),("OLS","ols","ols"),("MLP","network","net"),("Hybrid","mix","mix")).map(row=>{
      let m=met.at(row.at(1),default:none)
      let k=row.last()
      (row.first(),if m==none {"—"} else {num(m.candidate_rmse)}, if m==none {"—"} else {m.teacher_top_hits}, if m==none {"—"} else {num(m.mean_regret)},num(data.main.arms.at(k).seconds),num(data.holdout.arms.at(k).seconds))
    }))
] <scores>

An input-level diagnostic exposes one source of ambiguity. Grouping candidates by identical integer features within each validation board, we found distinct raw teacher scores (range above $10^(-8)$) on 2,292 of 2,471 boards. On 282 boards (11.41%) a group included an optimum and a strictly worse move. @alias shows one instance. A deterministic single-step scorer using only these features cannot separate the two candidates. Later search or tie breaking can still distinguish them. The proportion therefore measures ambiguity, not the probability of an execution error.

#figure(feature-example(),caption:[Validation stream 619000, first root, with J then Z to follow. Both candidates have features $(0,0,-4,-4,-2,3)$. Only the bottom three rows are shown. The calibrated three-step teacher favors (a).]) <alias>


== Training variability and replication

We first evaluated all five fits on the original holdout. Averaging times within stream and taking the median paired difference gave −0.183 s against OLS (95% interval −0.260 to −0.073) and −0.123 s against historical D3 (−0.253 to +0.060). @seeds shows the variation among individual fits.

#figure(kind:table,caption:[Median paired completion-time differences in seconds by training seed. The aggregate is computed before taking medians.])[
  #tab((1fr,auto,auto,auto),
    ("Training seed","Holdout vs OLS","New vs OLS","New vs D3"),
    refits.summary.fits.map(f=>{
      let id = str(f.training_seed)
      let arm = rep.arms.at(id)
      (id,dur(f.vs_ols_seconds.delta),dur(arm.vs_ols_seconds),dur(arm.vs_d3_seconds))
    })+(("Five-fit mean","−0.183",dur(rep.comparisons.ols.median_seconds),dur(rep.comparisons.d3.median_seconds)),))
] <seeds>

All 1,400 replication trials finished without a failed check. On the 200 new streams the corresponding differences were −0.053 s against OLS (−0.140 to +0.033) and +0.017 s against D3 (−0.060 to +0.073). The five-fit mean was faster, tied or slower on 112/1/87 streams against OLS and 98/0/102 against D3. The adjusted sign-test values were $p=0.177$ and $p=0.832$. The estimate against OLS shrank on fresh streams. Neither a consistent directional advantage nor equivalence is established.

== Input scheduling and irreversible errors

With clean inputs, the median times for serial, parallel and batched control were 19.333, 17.600 and 15.833 s. Each used 41,549 presses in total and produced the same 10,320 locked boards. The totals of 58,160, 52,809 and 47,687 ticks therefore reflect changes in timing at fixed placements. Parallel control saved exactly one tick for each combined input on every main and held-out stream, saving 5,351 and 5,441 ticks in aggregate. Its median paired reduction was 1.800 s in both blocks. Batching the drop saved a further 1.733 s on the main streams.

#figure(kind:table,caption:[Failed checks per lock and paired difference in the percentage of trials with any failure (batched minus parallel, 100 pairs per row). All three adjusted McNemar $p$-values are below 0.001.])[
  #tab((1fr,auto,auto,auto,auto),
    ("Fault","Parallel","Batched","Risk change","95% interval"),
    (("Periodic","main","noisy-"),("1% loss","stress","p1-"),("3% loss","stress","p3-")).map(r=>{
      let a = data.at(r.at(1)).arms
      let b = r.last()+"batch"
      let p = r.last()+"parallel"
      let x = sens.at(r.at(1)).at(b+"-"+p)
      let rate(k) = str(a.at(k).errors)+"/"+str(a.at(k).pieces)
      (r.first(),rate(p),rate(b),"+"+str(int(x.risk_diff_pp)),"["+x.risk_ci95_pp.map(i=>str(int(i))).join(", ")+"]")
    }))
] <faults>

With periodic faults, the batched strategy failed a check on 94 streams (@faults). Removing blackouts preserved all 100 perturbed board trajectories. Removing shift loss instead recovered all clean trajectories. An unreadable frame can postpone a decision. If a shift is lost in a tick that also commits the piece, the observation arrives too late to correct the position. In the random-loss blocks the parallel strategy preserved the clean trajectories at a cost of 1,113 and 3,411 extra ticks, respectively.

#figure(height-plot(),caption:[Observed maximum height on stream 660073 under 1% command loss. Markers denote failed checks at placements 66, 69, 82 and 98. The traces are aligned by lock index, independent of time.]) <locks>

Two top-outs illustrate distinct failure modes. On stream 660073 the batched strategy diverged after 65 identical boards. At tick 435 it had cleared 28 lines versus 31 for parallel control. Aligning by lock 98 instead gives 28 versus 38 because parallel control reached it at tick 510 (@locks). On main stream 620075 a vertical I touched a settled O in a high stack. Contact triggered a rejection rule and D1 issued no commands for 102 consecutive ticks. The I locked naturally in column 8 instead of column 10, followed by two locks without a plan. The run ended at 28 lines. These cases identify mechanisms but provide little precision on their incidence.

== Planning cost and paced execution

#figure(kind:table,caption:[Single-worker profile on 13 streams, in milliseconds. P95 is the median of per-run 95th percentiles. Work is mean time per run spent on rendering, parsing, planning and control, excluding simulator steps and audits.])[
  #tab((1fr,auto,auto,auto,auto),
    ("Condition","Read / tick","Plan / call","Plan P95","Work / run"),
    (("D1","d1"),("D3","d3"),("D3 + MLP","net"),("Sampled 7","sample7"),("Sampled 14","sample14")).map(row=>{
      let a=data.profile.arms.at(row.last())
      (row.first(),num(a.mean_read_ms),num(a.mean_plan_ms),num(a.median_plan_p95_ms),num(a.mean_work_ms,n:2))
    }))
] <cost>

Sampled depth fourteen cost 5.6 times as much per plan as D3 (@cost). A separate paced test ran 16 processes, each rotating eight configurations. All 128 runs met the 30 Hz input schedule. Wall-clock medians were 19.450, 17.634 and 15.850 s for the three clean schedules. Batched control with periodic faults still failed 39 checks. Meeting a deadline does not ensure that an input was delivered.

We profiled an AMD Ryzen 9 9955HX on Windows with Python 3.12.10 and NumPy 2.5.5, using one BLAS thread per worker. Fitting used PyTorch 2.9.1+cu128 on CPU. Paced measurements span the loop from initialization of the clock through the final frame, including waits. Browser rendering, desktop capture and operating-system input delivery are outside this measurement.

== Transfer to prefilled boards and duels

With one to three prefilled rows and a central gap one to four cells wide, D3 retained a median paired reduction of 0.767 s versus D1 (95% interval for D3 minus D1, −1.033 to −0.450). In a separate simulator experiment the two serial policies exchanged seats for each of 64 paired seeds, with a 120 s limit. The mirrored outcomes agreed. Each agent observed its own 64 × 64 crop. D3 won 59 seed pairs, lost four and drew one.


#figure(kind:table,caption:[D3 minus D1 per minute in the duel simulator. The first estimate divides total count differences by total minutes. The second averages seed-specific rates equally. Intervals resample 64 seeds, keeping both seats together.])[
  #let showrate(a) = {
    let rate(x) = num(x,n:3,signed:true)
    rate(a.estimate)+"  "+ci(a.ci95)
  }
  #tab((1fr,auto,auto),
    ("Outcome","Duration weighted [95% CI]","Equal seeds [95% CI]"),
    (("Cleared lines","lines"),("Gross attack","produced"),("Net sent","sent")).map(row=>{
      let a=checks.transfer.d3_minus_d1_per_minute.at(row.last())
      (row.first(),showrate(a.duration_weighted),showrate(a.equal_seed))
    }))
] <duel>

D3 cleared more lines per minute under either weighting (@duel). Attack estimates changed sign when short and long games received equal weight. All four attack intervals include zero. At 10 s the mean maximum column heights were 3.45 and 6.17 rows for D3 and D1. This post hoc snapshot is consistent with improved stack management. The experiment cannot isolate its causal contribution or predict outcomes against human opponents.


= Discussion and limitations

*Planning depth.* Three-piece search changes the placements enough to improve completion time. At greater depth, a width-limited beam can prune the eventual best line before future pieces contribute. With geometric discounting, the fourteenth reward receives only $0.75^(13) approx 0.024$ of the first reward's weight. This is a possible explanation for infrequent trajectory changes. It was not tested by varying the discount. A fixed width also allows different amounts of computation. A useful follow-up would fix planning time, then trade beam width against the number of sampled futures.

*Representation and supervision.* Regression error gives equal weight to every candidate, including moves that the planner would discard. A ranking loss could emphasize small differences between plausible actions, but it cannot recover spatial information absent from the inputs. A controlled test should cross the loss function with a representation that retains the column profile and future piece identities. It should measure top-move regret and end-to-end time on untouched streams, with new training data and multiple independent fits.

*Scope.* The seed ledger for the historical linear coefficients is incomplete, so earlier exposure to evaluation streams cannot be excluded. The five refits share the same training sample and teacher. Synthetic command loss omits long occlusions and dropped hard drops. Zero observed failures under these conditions leaves residual risk. The restricted action set, simulator clock and one timing host limit extrapolation.

= Conclusion

For this 40-line task, D3 with parallel movement and a final observation before hard drop provides a reproducible reference. Short verified lookahead and input scheduling produced the clearest repeatable time savings. Extending a single sampled path rarely changed play beyond seven plies. The independent replication leaves the time benefit of the six-feature MLP unresolved.

#pagebreak(weak:true)
#heading(level:1,numbering:none,"Appendix A. Sensitivity analysis")
#figure(kind:table,caption:[Complete pairs. Counts are faster / tied / slower. The interquartile mean (IQM) and bootstrap interval are in seconds. Adjusted sign tests share a family with the three fault comparisons in @faults.])[
  #tab((1fr,auto,auto,auto,auto),
    ("First minus second","Counts","IQM","95% interval","Holm p"),
    (
      ("main","d3-d1","D3 − D1"),
      ("main","sample14-sample7","Sampled 14 − 7"),
      ("main","net-ols","MLP − OLS"),
      ("main","parallel-d3","Parallel − serial"),
      ("main","batch-parallel","Batched − parallel"),
      ("holdout","d3-d1","D3 − D1"),
      ("holdout","net-ols","MLP − OLS"),
      ("holdout","parallel-d3","Parallel − serial"),
    ).map(r=>{
      let e=sens.at(r.first()).at(r.at(1))
      let label=if r.first()=="main" {"Main"} else {"Holdout"}
      ([#label #h(5pt) #r.last()],(e.faster,e.tied,e.slower).map(str).join("/"),dur(e.iqm_s),ci(e.iqm_ci95_s),if e.p_holm < 0.001 {"<0.001"} else {num(e.p_holm)})
    }))
] <robust>

Imputing 90 s for the incomplete D1 trial changes the main D3 minus D1 IQM to −1.090 s (−1.350 to −0.832). The direction is robust to this particular penalty. A high fraction of ties reduces the information in a sign test. For sampled 14 versus 7 only 20 pairs contribute to that test.

#heading(level:1,numbering:none,"Data and code availability")
The accompanying source archive contains the protocol, trial tables, fitted weights, diagnostics and figure inputs in #raw("docs/benchmarks/40l/"). Its README separates recomputation from frozen-policy reruns, fitting and hardware-dependent timing. The #raw("tetris_ai/sprint_*.py") modules implement these stages. The English manuscript and all figures can be rebuilt from the included Typst sources.

#bibliography("references.bib",style:"ieee",title:"References")
