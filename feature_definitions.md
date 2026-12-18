# Definitions of the 27 model inputs

`Y` is the release year of a record. Windows `[Y-3, Y-1]` contain records released in those years.
Ratios equal 1 (momentum, specialization) or 0 (other ratios) when the denominator is 0.
Sales are the lifetime global sales stored in the VGChartz file (million copies), so every
sales-based history includes copies sold after the forecast origin (post-origin leakage, L2).

## Original inputs (columns of the enhanced workbook, `MAIN_DATASET.xlsx` / `ADY201m_enhanced_v2.xlsx`)

| Input | Type | Definition | Tier |
|---|---|---|---|
| Genre | cat | Genre of the record | A |
| Platform | cat | Platform of the record | A |
| Platform_Manufacturer | cat | Manufacturer of the platform | A |
| Platform_Lifecycle_Stage | cat | Stage of the platform life cycle at Y | A |
| ConsoleGen | cat | Console generation (Gen_5 ... Gen_8, Other) | A |
| Year | num | Release year Y | A |
| Years_Since_Platform_Launch | num | Y minus the platform launch year | A |
| Pub_Prev3Y_Count | num | Records of the publisher released in [Y-3, Y-1] | A |
| Genre_Prev3Y_Count | num | Records of the genre released in [Y-3, Y-1] | A |
| Platform_Prev3Y_Count | num | Records of the platform released in [Y-3, Y-1] | A |
| SameGenre_Releases_PrevYear | num | Records of the genre released in Y-1 | A |
| Platform_Cumulative_Titles | num | Records of the platform released before Y (computed by the code; frozen at the training cut-off for later rows) | A |
| Platform_Cumulative_Sales | num | Sales of the platform's records released before Y (as above) | B |
| Pub_Prev3Y_AvgSales | num | Mean sales of the publisher's records in [Y-3, Y-1] | B |
| Genre_Prev3Y_AvgSales | num | Mean sales of the genre's records in [Y-3, Y-1] | B |
| Platform_Prev3Y_AvgSales | num | Mean sales of the platform's records in [Y-3, Y-1] | B |
| Genre_vs_Market_Avg | num | Genre_Prev3Y_AvgSales / market mean sales in [Y-3, Y-1] | B |
| Publisher_MarketShare_Prev3Y | num | Publisher's total sales / market total sales in [Y-3, Y-1] | B |
| Genre_Trend_Momentum | num | Genre mean sales in Y-1 / Genre_Prev3Y_AvgSales | B |
| PubGenre_Specialization | num | Mean sales of the publisher in this genre / publisher mean sales, [Y-3, Y-1] (workbook version not reproduced exactly) | B |
| GenrePlatform_Fit | num | Mean sales of the genre on this platform / genre mean sales, [Y-3, Y-1] (workbook version not reproduced exactly) | B |
| Is_Sequel | num | 1 if the record is a later entry of a series (workbook rule not reproducible) | B |
| Publisher_Tier | cat | Major / Mid / Small, fixed in the workbook from sales up to 2012 (thresholds near 212M and 10M) | C |
| Prev_Franchise_TitleCount | num | Earlier records of the franchise, cumulative in file order (includes same-year ports) | C |
| Prev_Franchise_MaxSales | num | Best sales of earlier franchise records, cumulative in file order | C |
| Num_Platforms | num | Platforms the title appears on in the whole file (includes later ports) | C |
| Is_Multiplatform | num | 1 if Num_Platforms > 1 | C |

A franchise is the workbook label `Franchise` (up to the first two words of the title before a colon or digit, with manual exceptions).

## Rebuilt inputs (gap G = 0-3)

Every history statistic for a record released in year Y uses only records released in years <= Y-1-G
(three-year windows become [Y-3-G, Y-1-G]); attributes (Genre, Platform, Platform_Manufacturer,
Platform_Lifecycle_Stage, ConsoleGen, Year, Years_Since_Platform_Launch) are unchanged. In addition:

* Publisher_Tier: rank of the publisher by cumulative number of titles released up to Y-1-G; ranks 1-10 Major, 11-50 Mid, others Small.
* Prev_Franchise_TitleCount / Prev_Franchise_MaxSales: franchise records released up to Y-1-G (no same-year ports, no file order).
* Platform_Cumulative_Titles / _Sales: platform records released up to Y-1-G.
* Num_Platforms: platforms on which the same title (same name) was released up to Y (a simultaneous launch is treated as announced); Is_Multiplatform = Num_Platforms > 1.
* Is_Sequel: 1 if the title contains a numeral (2-19 or II-X) or the franchise has a record released up to Y-1-G.

Strict-13 = Genre, Platform, Platform_Manufacturer, Platform_Lifecycle_Stage, ConsoleGen, Year,
Years_Since_Platform_Launch, Pub_Prev3Y_Count, Genre_Prev3Y_Count, Platform_Prev3Y_Count,
SameGenre_Releases_PrevYear, and the rebuilt (G=0) Is_Sequel and Prev_Franchise_TitleCount.
