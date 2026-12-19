# Dataset provenance

## Selected topic

Airbnb — guest opinions about accommodation, location, cleanliness, hosts, amenities, and the overall stay experience.

## Source

- **Dataset:** Inside Airbnb detailed review data
- **City/snapshot:** Albany, New York, United States
- **Snapshot date:** 2026-09-14
- **Source page:** https://insideairbnb.com/get-the-data/
- **Direct review file:** https://data.insideairbnb.com/united-states/ny/albany/2026-09-14/data/reviews.csv.gz
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **License URL:** https://creativecommons.org/licenses/by/4.0/
- **Maintainer:** Inside Airbnb

## Collection and filtering

The data was downloaded from the publicly downloadable Inside Airbnb review snapshot. The project filters the detailed review file to:

- 200 unique, nonblank reviews selected with an English-oriented heuristic (a few non-English reviews, e.g. German and Spanish, still passed the filter and are kept as-is);
- text between 20 and 500 characters;
- at least 95% ASCII characters;
- one row per unique case-insensitive cleaned text.

HTML tags such as `<br/>` present in some reviews are removed by the cleaning step.

The review text is stored in `data/posts.csv` with `post_id`, `created_at`, and `text`.

## Known limitations

This is a city-specific guest-review dataset for Albany, not a representative sample of all Airbnb users or all social-media discussions. The dataset contains historical accommodation reviews rather than real-time social-media posts. Some comments may include names or personally identifying detail in the original source; the subset should be reviewed before public submission.

The team must credit Inside Airbnb and include the CC BY 4.0 citation in the final report. The raw source file is not copied into the repository; `data/posts.csv` contains only the filtered review-text subset.
