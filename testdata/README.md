# Test CSVs: Hong Kong typhoons

Eight-point tracks for the Track / Forecast tabs, in the same column format as the
manual example (`Time, Latitude, Longitude, Wind Speed, Pressure, Sea Surface Temperature`).
Times are HKT (UTC+8). Coordinates are north/east, so the parser must keep them positive.

**Values are approximate best-track reconstructions rounded for testing, not official HKO
or JTWC data.** Winds are 1-minute sustained estimates so the Saffir-Simpson key applies.
Do not quote them as observations.

| File | Storm | What it exercises |
|---|---|---|
| hk_mangkhut_2018.csv | Mangkhut, 16 Sep 2018 | DMS coords, Cat 4 peak, fast WNW motion, landfall Taishan |
| hk_hato_2017.csv | Hato, 23 Aug 2017 | Decimal degrees, unit-less numbers, Cat 3 peak |
| hk_vicente_2012.csv | Vicente, 23-24 Jul 2012 | 6 h cadence, slow motion, midnight rollover |
| hk_hagupit_2008.csv | Hagupit, 23-24 Sep 2008 | DMS, midnight rollover, Cat 2 peak |
| hk_koppu_2009.csv | Koppu, 14-15 Sep 2009 | Semicolon separators, Cat 1 peak, weakens to TD |
| hk_nida_2016.csv | Nida, 1-2 Aug 2016 | Preamble lines before the header, midnight rollover |
| hk_merbok_2017.csv | Merbok, 12-13 Jun 2017 | TS / TD categories only, midnight rollover |

Load with "Import CSV..." on the Track tab, then check: 8 of 8 points plotted, categories
in the key, Forecast tab shows 4 predicted points plus the cone, Track tab shows none.
