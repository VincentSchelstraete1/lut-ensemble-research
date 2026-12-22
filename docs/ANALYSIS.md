# Analysis

Three tools: `lutens analyze` compares the members of an ensemble, `lutens report --seeds` compares
strategies over training seeds, and the planner page shows what is still missing. All of them use development
rows. None of them can read `reserve` or `final_test`.

## 1. Members of one ensemble

```bash
lutens analyze runs/baseline/neuralut-xs-n4-s1101 --out runs/analysis/neuralut-xs-n4-s1101
```

It writes one file, `analysis.json`, and changes nothing in the run. Several runs form a pool, as in
`lutens select`. `lutens dashboard` shows the file under **Ensemble explorer**.

It uses the `select` rows only, and refuses any other role. These numbers are meant to be looked at while
choosing members, and that is what `select` is for. `explore` stays unseen until a choice is frozen.

| Number | Meaning |
|---|---|
| Accuracy alone | One member's accuracy. Tied classes share the credit, as everywhere in this project. |
| Tied rows | Rows where a member's highest score is shared by several classes. Few-bit scores tie often. |
| Agreement | How often two members give the same class. A tied member gives each class part of its vote. |
| Error correlation | Correlation of being right, from −1 to 1. Near 0 means that errors fall independently. Unknown if a member is equally right on every row. |
| Adds (`rescue`) | Rows that one member gets right and another gets wrong. |
| Without | The ensemble after removing only this member. |
| At least one member is right | The limit for rules that pass on one member's answer per row. It is **not** a limit for a sum, which can be right where every single member is wrong. |

Members trained together learn to share the work. A low accuracy alone, or a low agreement, is therefore not
a fault, and neither says by itself which member can go.

## 2. Comparisons over training seeds

```bash
lutens report runs/experiments/* --seeds
```

The same tables are on the pages **Model comparison** and **Pruning**. The calculations are in one file,
`src/lutens/stats.py`, which both use.

- **The unit is one training seed.** Thousands of rows, or 32 random subsets of one ensemble, are not
  repeats of an experiment. Subsets are averaged per seed first.
- **Comparisons are paired by seed**, and only made between runs with the same rows and budget.
- **Interval:** 95% t-interval of the mean difference. It assumes roughly normal differences, which a few
  seeds cannot confirm.
- **p-value:** exact sign-flip test, two-sided, adjusted with Holm for all comparisons of one ensemble.
- **Effect size:** Hedges' g of the paired differences. With three seeds it is very uncertain.

| Reading | Meaning |
|---|---|
| One seed | No spread is known. |
| Exploratory | With this few seeds the test cannot go below 5%, whatever the values are. |
| Not shown | The adjusted p-value is above 5%. That does not prove equality. |
| Supported | The adjusted p-value is at most 5%, on development rows. |

The smallest possible p-value is 2 / 2ⁿ: 0.25 for three seeds, 0.063 for five, 0.031 for six. Holm raises it
with every further comparison, so six seeds support **one** planned comparison and ten seeds about 25. **Three
seeds are always exploratory here, also when the interval excludes zero.** Choose the number of seeds and the
main comparisons before the final experiments.

## 3. Plans

A plan is a file in [`plans/`](../plans/README.md). It can hold a `question`, a `hypothesis` and a `decision`
rule. Write them before the runs start, and commit the file: git then shows that they came first.

The **Planner** page reads these files and shows what is finished, started or missing, and whether an equal
run exists in another folder. "New plan" writes the text of a plan file for you to save. The page starts
nothing and saves nothing.
