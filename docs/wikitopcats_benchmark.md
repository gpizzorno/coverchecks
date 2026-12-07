# The wiki-topcats Subsamples

This note describes the 25 subsamples of the *wiki-topcats* network used by the comparison paper to score its methods (Section 6). The criteria paper also read the first five. The note covers the choice of the network, the sampling design, the subsamples themselves, the command that rebuilds them, and the aggregation and scoring of sweeps on them.

## 1. The Network

The comparison paper asks whether the ranking of methods found on planted graphs transfers to real networks. A real network for that test had to be directed, like the planted graphs. It also had to carry an overlapping reference cover, so that the memberships added by a method can be scored. That cover could not be derived from the graph's own structure. *wiki-topcats* (Yin et al. 2017) meets these conditions. Its arcs are Wikipedia's hyperlinks between articles, and its reference cover is the set of categories assigned to each article by its editors. The categories overlap, and they record an article's topic, not the links read by a method. The network carries no edge weights.

The full network was measured from its source files.

| Measure | Value |
|---|---:|
| Articles with a category | 1,791,489 |
| Arcs | 28,511,807 |
| Categories | 17,364 |
| Categories of 50 to 400 articles | 14,981 |
| Articles in more than one category | 977,013 |
| Share of articles in more than one category | 54.5% |
| Mean categories per article | 2.66 |
| Most categories of one article | 134 |
| Smallest category | 0 |
| Median category | 149 |
| Largest category | 418,223 |

## 2. Subsampling

At 1.79 million nodes, the network is beyond the reach of most of the methods compared, so they were run on subsamples of it. The measurements above rule out two simpler ways of reducing the network. The largest categories are themselves too large, since one holds 418,223 articles. A uniform sample of articles is too sparse. A sample of 8,000 articles, the article budget of the snowball sampling below, is 0.45 percent of the network, so it would keep on average fewer than one of the 149 articles of a median category, and about 570 of the 28.5 million arcs.

Each subsample was drawn instead by snowball sampling over categories. A seed category is drawn at random to start a pool of categories, and the category sharing the most articles with the pool is added repeatedly, until a budget of categories or of articles is reached. A subsample is therefore a topically coherent region of Wikipedia, with links between its communities. An arbitrary union of unrelated categories would have few such links, and would make detection trivially easy.

The algorithm (`coverchecks/benchmarks/wikitopcats.py`) has six steps:

1. The categories of 50 to 400 articles are kept.
2. A seed category is drawn from them by a seeded generator.
3. The category that shares the most articles with the pool is added, one at a time and provided it shares at least ten, until the pool holds 60 categories or 8,000 articles.
4. A pool of fewer than 20 categories or fewer than 1,000 articles is rejected, and another seed is drawn.
5. The directed subgraph is induced on the pool's articles, in one pass over the edge file for all subsamples, and the articles with no link inside it are dropped.
6. Each category is restricted to the articles that remain, and a category left empty is dropped.

The categories of one subsample are unavailable to those drawn after it, so no two subsamples share a category.

The screen of step 4 is necessary because not every seed is usable. Some categories are topically isolated, in that no other category in the size band shares ten articles with them. A subsample grown from such a seed would consist of its seed category alone, a graph of at most 400 nodes and one community, which any method would recover. Of the 34 seeds drawn for the 25 subsamples, nine failed the screen. The screen was fixed before any method was scored (the comparison paper, Section 6.1). It reads the category file alone, so its cost is negligible beside the pass over the edge file.

## 3. The 25 Subsamples

| Stem | Seed category | Nodes | Arcs | Cats. | Overlap | Cats./node | Reciprocity |
|---|---|---:|---:|---:|---:|---:|---:|
| `sub00` | Teen_sitcoms | 5,746 | 20,173 | 60 | 43.5% | 1.76 | 28.2% |
| `sub01` | Pseudoscience | 5,933 | 23,823 | 60 | 26.4% | 1.34 | 31.9% |
| `sub02` | Olympic_bronze_medalists_for_Czechoslovakia | 4,627 | 20,058 | 60 | 66.0% | 2.58 | 42.5% |
| `sub03` | American_progressive_rock_music_groups | 7,029 | 43,619 | 52 | 25.6% | 1.34 | 29.2% |
| `sub04` | Government_ministers_of_Iran | 4,975 | 16,391 | 60 | 47.7% | 1.93 | 29.1% |
| `ext00` | Stochastic_processes | 7,878 | 90,726 | 55 | 20.8% | 1.26 | 22.3% |
| `ext01` | 2005_CONCACAF_Gold_Cup_players | 2,832 | 6,343 | 60 | 64.1% | 2.65 | 21.5% |
| `ext02` | Jewish_footballers | 2,381 | 4,483 | 60 | 67.7% | 2.53 | 31.6% |
| `ext03` | Houston_Aeros_players | 3,324 | 12,296 | 60 | 55.6% | 1.96 | 46.0% |
| `ext04` | Olympic_silver_medalists_for_West_Germany | 3,692 | 8,269 | 60 | 53.4% | 2.03 | 51.4% |
| `ext05` | Split_EPs | 3,726 | 5,561 | 40 | 22.3% | 1.30 | 66.6% |
| `ext06` | Television_news_anchors_in_Los_Angeles,_California | 6,069 | 26,818 | 60 | 46.3% | 1.96 | 35.1% |
| `ext07` | New_Zealand_Test_cricketers | 4,461 | 20,587 | 60 | 62.5% | 2.27 | 27.7% |
| `ext08` | Commanders_of_the_Royal_Victorian_Order | 6,158 | 35,951 | 60 | 44.7% | 2.22 | 58.0% |
| `ext09` | Argentine_football_managers | 1,714 | 3,123 | 60 | 65.6% | 3.02 | 28.4% |
| `ext10` | New_Age_writers | 5,300 | 26,124 | 60 | 45.3% | 1.76 | 36.4% |
| `ext11` | Knights_Commander_of_the_Order_of_the_Indian_Empire | 5,142 | 20,005 | 60 | 41.9% | 1.74 | 31.0% |
| `ext12` | Rhino_Records_albums | 6,345 | 19,441 | 60 | 33.7% | 1.71 | 51.4% |
| `ext13` | Water_pollution | 6,726 | 50,430 | 60 | 20.7% | 1.27 | 24.5% |
| `ext14` | Point-and-click_adventure_games | 7,171 | 23,382 | 49 | 37.5% | 1.56 | 29.1% |
| `ext15` | American_Civil_War_prisoners_of_war | 6,149 | 22,672 | 55 | 35.7% | 1.58 | 45.6% |
| `ext16` | Scottish_lawyers | 6,477 | 21,329 | 46 | 23.5% | 1.35 | 38.5% |
| `ext17` | Female_field_hockey_players | 2,766 | 6,649 | 60 | 59.6% | 2.46 | 60.9% |
| `ext18` | United_Kingdom_labour_case_law | 6,742 | 28,535 | 60 | 21.9% | 1.28 | 27.2% |
| `ext19` | Athletes_(track_and_field)_at_the_1995_Pan_American_Games | 3,814 | 9,070 | 60 | 43.9% | 1.78 | 43.0% |

Overlap is the share of nodes in more than one category, and reciprocity is the share of arcs with their reverse also present. The 20 `ext` subsamples continue the draw of the first five.

No two of the 25 share a category, but they can share articles. Of the 300 pairs, 58 share more than four articles and two share more than 500. The pair that shares the most, `sub02` and `ext03`, has 2,376 articles in common, 71 percent of `ext03`. The 25 are therefore not independent graphs (the comparison paper, Sections 6.1 and 10.2).

`runs/wikitopcats_screen.json` records every seed drawn, whether kept or discarded, and the articles shared by each pair. `scripts/record_wikitopcats_screen.py` replays the screen.

## 4. Rebuilding the Subsamples

```sh
# needs data/wiki-topcats/ (481 MB, with the download in data/README.md)
python scripts/build_wikitopcats.py --data-dir data --n 5 --extend 20
# writes data/wiki-topcats-subsamples/sub00 ... sub04 and ext00 ... ext19 (.json.gz), index.json and ext_index.json
```

The draw is seeded, so the command rebuilds the 25 subsamples of Section 3. Its options set the design of Section 2.

| Option | Default | Effect |
|---|---:|---|
| `--min-category-size`,<br />`--max-category-size` | 50, 400 | Size band of the categories. |
| `--min-shared` | 10 | Snowball's tightness (a higher value gives smaller, more coherent subsamples). |
| `--max-categories` | 60 | Category budget. |
| `--target-nodes` | 8,000 | Article budget (whichever budget is reached first stops the snowball). |
| `--min-categories`,<br />`--min-nodes` | 20, 1,000 | The screen. |
| `--random-seed` | 42 | Seed draw. |

Each file holds the induced edge list, the reference cover, the category names, and the parameters of the construction. A rebuild reads the 481 MB source, so the files are best built once and copied to the machine that runs the sweeps.

```python
from coverchecks.datasets import load_dataset
graph = load_dataset('wikitopcats:sub00', 'data')          # the graph alone

from coverchecks.benchmarks import load_subsample
sub = load_subsample('data/wiki-topcats-subsamples/sub00.json.gz')
sub.graph, sub.ground_truth, sub.category_names, sub.stats()
```

## 5. Sweeps on the Subsamples

The same grid is run on every subsample, with one run directory for each, and the results are aggregated over the subsamples. `coverchecks.cluster.aggregate_runs` reports the mean of each parameter combination over the subsamples, and the half-width of its confidence interval. Rows are grouped by the parameter columns and not by `combination_id`, which includes the graph's label.

The subsamples differ widely, with overlap from 21 to 68 percent, so two configurations of a method are compared in pairs. The difference between the two is taken within each subsample before aggregation. Pairing removes the variation between subsamples from the interval.

A sweep reports two kinds of agreement under similar names.

| Columns | Agreement between | Criterion |
|---|---|---|
| `omega_mean`, `onmi_mean`, `ari_mean` | The covers of different seeds. | Stability |
| `gt_omega_mean`, `gt_onmi_mean`, `gt_f1_mean` | Each seed's cover and the categories. | Accuracy |

Accuracy is scored over all of a subsample's nodes, so a node left out of every community counts against the method. `gt_onmi` is NMI_max (McDaid et al. 2013), not the normalization of Lancichinetti et al. (2009), which does not reach zero for unrelated covers. On one subsample, the latter scored a single all-node community 0.5000 and a cover detected on the same graph 0.0171, whereas NMI_max scored the single community zero (the criteria paper, Section 3.3).

## 6. Limitations

- **Categories are not communities.** They form a topical taxonomy, and a category can be coherent in topic and diffuse in its links. This limits the score within reach of any method, so a comparison of methods on the same subsample is more informative than the value of a score.
- **The subsamples are a construction.** The snowball, the size band, and the screen are choices, and each changes the difficulty of the task. Section 4 lists the options so that they can be varied.
- **The subsamples are coherent by design.** Snowball sampling yields one topical region, which is a harder task than an arbitrary union of categories and is not representative of Wikipedia as a whole.
- **The subsamples are not independent.** No two share a category, but 58 of the 300 pairs share more than four articles (Section 3).
- **Nodes are the network's internal identifiers.** `wiki-topcats-page-names.txt` maps them to article titles, and the subsample files do not carry titles.

## References

- Lancichinetti, A., Fortunato, S., and Kertész, J. (2009). Detecting the overlapping and hierarchical community structure in complex networks. *New Journal of Physics* 11, 033015.
- McDaid, A. F., Greene, D., and Hurley, N. (2013). Normalized mutual information to evaluate overlapping community finding algorithms. arXiv:1110.2515.
- Yin, H., Benson, A. R., Leskovec, J., and Gleich, D. F. (2017). Local higher-order graph clustering. *KDD 2017*.
