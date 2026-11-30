# Processing example: WineID 102341

## Before (P1 cleaned `data/dataset/wines.csv`)

| column | value |
|---|---|
| WineName | Fine Ruby Port |
| Type | Dessert/Port |
| Elaborate | Assemblage/Port Blend |
| Grapes | ['Touriga Nacional', 'Touriga Franca', 'Tinta Roriz'] |
| Harmonize | ['Sweet Dessert', 'Cake', 'Fruit', 'Soft Cheese'] |
| ABV | 19.0 |
| Country | Portugal |
| RegionID | 1031 |
| RegionName | Porto |
| WineryID | 10736 |
| WineryName | Cockburn's |

## After step 1: normalized attributes (`wines_normalized.csv`)

| column | value | what changed |
|---|---|---|
| Type | Dessert/Port | unchanged |
| Style | Assemblage | split from `Elaborate` |
| BlendFamily | Port Blend | split from `Elaborate` (empty for varietals / generic blends) |
| Grapes | Tinta Roriz, Touriga Franca, Touriga Nacional | de-duplicated |
| PrimaryGrape | Touriga Nacional | first listed grape |
| Foods | Fruit, Soft Cheese, Sweet Dessert | synonyms merged (46 -> 37 values) |
| FoodGroups | Cheese, Dessert & Fruit | new: 8 food groups |
| ABVLevel | fortified/spirit (>=16%) | new: 5 levels from ABV 19.0% |
| Country / Region / Winery | Portugal / Porto / Cockburn's | kept as IDs + hierarchy |

## After step 2: knowledge graph triples (12 wine triples + 5 hierarchy triples)

```
(wine:102341 (Fine Ruby Port), has_type, type:Dessert/Port)
(wine:102341 (Fine Ruby Port), has_style, style:Assemblage)
(wine:102341 (Fine Ruby Port), blend_family, blend:Port Blend)
(wine:102341 (Fine Ruby Port), made_from, grape:Tinta Roriz)
(wine:102341 (Fine Ruby Port), made_from, grape:Touriga Franca)
(wine:102341 (Fine Ruby Port), made_from, grape:Touriga Nacional)
(wine:102341 (Fine Ruby Port), pairs_with, food:Fruit)
(wine:102341 (Fine Ruby Port), pairs_with, food:Soft Cheese)
(wine:102341 (Fine Ruby Port), pairs_with, food:Sweet Dessert)
(wine:102341 (Fine Ruby Port), abv_level, abv:fortified/spirit (>=16%))
(wine:102341 (Fine Ruby Port), made_by, winery:10736 (Cockburn's))
(wine:102341 (Fine Ruby Port), from_region, region:1031 (Porto))
# hierarchy reached from this wine
(region:1031 (Porto), in_country, country:Portugal)
(winery:10736 (Cockburn's), located_in, region:1031 (Porto))
(food:Fruit, in_food_group, foodgroup:Dessert & Fruit)
(food:Soft Cheese, in_food_group, foodgroup:Cheese)
(food:Sweet Dessert, in_food_group, foodgroup:Dessert & Fruit)
```

## After step 3: feature vector (15 non-zero of 1403 dims, L2-normalized)

Processed variant (field-balanced, IDF-weighted):

| feature | weight |
|---|---:|
| `winery=10736` | 0.624 |
| `region=1031` | 0.421 |
| `type=Dessert/Port` | 0.403 |
| `country=Portugal` | 0.301 |
| `abv=fortified/spirit (>=16%)` | 0.250 |
| `style=Port Blend` | 0.159 |
| `grape=Tinta Roriz` | 0.127 |
| `grape=Touriga Franca` | 0.127 |
| `grape=Touriga Nacional` | 0.116 |
| `food=Fruit` | 0.114 |
| `foodgroup=Dessert & Fruit` | 0.110 |
| `food=Sweet Dessert` | 0.080 |
| `food=Soft Cheese` | 0.071 |
| `foodgroup=Cheese` | 0.070 |
| `style=Assemblage` | 0.070 |

Raw variant for comparison (13 non-zero of 1476 dims, every value weight 1 before L2): `abv=19.0`, `country=Portugal`, `elaborate=Assemblage/Port Blend`, `grape=Tinta Roriz`, `grape=Touriga Franca`, `grape=Touriga Nacional`, `harmonize=Cake`, `harmonize=Fruit`, `harmonize=Soft Cheese`, `harmonize=Sweet Dessert`, `region=1031`, `type=Dessert/Port`, `winery=10736`

## After step 4: knowledge card (`wine_cards.jsonl`)

```
# Fine Ruby Port (WineID 102341)
Type: Dessert/Port · Assemblage (Port Blend)
Grapes: Tinta Roriz, Touriga Franca, Touriga Nacional
Origin: Porto, Portugal · Winery: Cockburn's
Alcohol: 19% · level: fortified/spirit (>=16%)
Pairs with: Fruit, Soft Cheese, Sweet Dessert [groups: Cheese, Dessert & Fruit]
Before 2020: 19 likes / 62 ratings, mean 3.35
```

History-only stats: 62 ratings, 19 likes, like rate 0.31 (computed from ratings before 2020).
