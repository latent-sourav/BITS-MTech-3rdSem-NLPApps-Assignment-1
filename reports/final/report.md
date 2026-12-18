# Social Media Sentiment and Emotion Analysis

- **Posts analyzed:** 200
- **Provider/model:** gemini / `gemini-3.5-flash-lite`
- **Overall sentiment:** Positive
- **Dominant emotion:** joy

## Dataset and method

- **Selected subject:** Airbnb.
- **Data source:** Inside Airbnb detailed review data, Albany, New York snapshot dated 14 September 2026.
- **Source:** https://insideairbnb.com/get-the-data/
- **Direct review file:** https://data.insideairbnb.com/united-states/ny/albany/2026-09-14/data/reviews.csv.gz
- **License and permission:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Collection:** 200 unique, nonblank guest-review posts were selected from the public snapshot after filtering for English-oriented text, text length between 20 and 500 characters, at least 95% ASCII characters, and case-insensitive duplicates.
- **Cleaning:** URLs and mentions are removed, while hashtags and emoji are preserved. Blank rows and case-insensitive duplicates are removed. In this prepared subset, 200 rows were read and all 200 remained usable.
- **LLM integration:** Gemini Developer API with the `gemini-3.5-flash-lite` model, temperature 0, JSON output, 25-post batches for initial runs, and smaller 10-post batches for the final successful completion.
- **Processing:** The prompts classify each post, validate the exact post IDs and JSON schema, and save completed batches for resume support.

## Sentiment distribution

- Negative: 1.00% (2 posts)
- Neutral: 1.50% (3 posts)
- Positive: 97.50% (195 posts)

## Recurring themes

- cleanliness and location: 9 posts
- host hospitality and location: 4 posts
- location and cleanliness: 4 posts
- host and neighborhood: 4 posts
- apartment and location: 4 posts
- apartment features and location: 3 posts
- apartment and host: 3 posts
- location and noise: 3 posts
- apartment features: 3 posts
- cleanliness and host: 2 posts

## Recurring concerns

- neighborhood and comfort issues: 1 negative posts
- cleanliness and broken furniture: 1 negative posts

## Potentially emerging topics

- cleanliness and location: 3 earlier-half vs 6 later-half posts
- location and host communication: 0 earlier-half vs 2 later-half posts
- location and check-in: 0 earlier-half vs 2 later-half posts
- location: 0 earlier-half vs 2 later-half posts
- location and noise: 1 earlier-half vs 2 later-half posts

Potential emergence compares topic counts in the earlier and later halves of available timestamped posts; it is descriptive, not a causal trend.

## Representative posts

- **airbnb-15066586** (Positive, joy; topic: apartment features and stay; confidence: 0.90): “Large apartment; nice kitchen and bathroom. Kenneth left drinks for us which was so nice. His cousin lives upstairs, and she was very nice and helpful, too. The internet only worked about half the time, and everything on the street can be heard from the main bedroom. Wonderful stay- it was exactly what we needed. It is not in the best area of town, but I never felt unsafe.” Evidence: “Wonderful stay- it was exactly what we needed.”.
- **airbnb-38893053** (Negative, frustration; topic: neighborhood and comfort issues; confidence: 0.90): “The flat is not in a good area, while we were fine you do have to be careful (even our cab driver told us that) I wouldn't stay again. The flat also does not have air con- the large bedroom had an obnoxiously loud fan which kept the one room cool, the rest of the house is very hot. So if you are going to stay here bear these things in mind.” Evidence: “I wouldn't stay again. The flat also does not have air con”.
- **airbnb-146372642** (Neutral, other; topic: noise versus convenience; confidence: 0.85): “There is a bar right outside the bedroom window so if you are not planning on staying out late it is very loud. The apartment is very clean and nicely furnished and the bed is very comfortable. The location is great for going out.” Evidence: “if you are not planning on staying out late it is very loud”.
- **airbnb-21810844** (Positive, joy; topic: host hospitality and location; confidence: 0.90): “This may be a little late, but just to say Kenneth was quick to respond to our request. He left some supplies in the refrigerator and kindly showed us round downtown Albany. We were without a car and he arranged for his cousin Kristina to take us to supermarket. <br/>The apartment is large, clean with many original features. It is situated in an historical area that is fairly central, although like the rest of Albany you have to climb a steep hill to get to it if you are on foot. <br/>” Evidence: “The apartment is large, clean with many original features.”.
- **airbnb-27434334** (Positive, joy; topic: apartment cleanliness and convenience; confidence: 0.90): “The apartment was very clean and convenient to downtown. One thing to keep in mind: one bedroom is huge and the other is tiny, so if you're traveling with a friend you might have to flip a coin. :)” Evidence: “The apartment was very clean and convenient to downtown.”.

### Manual review of representative posts

1. **airbnb-15066586:** The Positive/Joy classification is reasonable. The post explicitly praises the kitchen, bathroom, host, cousin, and overall stay, despite minor noise and internet concerns.
2. **airbnb-38893053:** The Negative/Frustration classification is reasonable. The safety warning, neighborhood concern, no air conditioning, loud fan, heat, and decision not to stay again strongly indicate dissatisfaction.
3. **airbnb-146372642:** The Neutral/Other classification is reasonable because the post balances serious noise complaints against cleanliness, comfort, and a convenient nightlife location. The model should be reviewed carefully because overall intensity may make this more negative or more mixed for a human reader.
4. **airbnb-21810844:** The Positive/Joy classification is reasonable. The host responsiveness, supplied items, help with transportation, clean apartment, and convenient location support this label.
5. **airbnb-27434334:** The Positive/Joy classification is reasonable. The positive cleanliness and convenience evidence is qualified only by a minor room-size difference.

The output is broadly consistent for these five examples. Confidence values represent the model's own self-assessment and are not calibrated accuracy probabilities.

## Challenge post

- Overall sentiment: **Negative**
- Emotions: excited, furious, frustrated
- Confidence: 0.95
- Justification: Although the interface received positive feedback, the overall sentiment is negative because critical functionality issues (crashing during payments) and poor customer support caused the user to become 'furious', outweighing the initial praise.

### Aspect-level sentiment

- interface — Positive (evidence: “the interface looks much cleaner”)
- app stability — Negative (evidence: “the app keeps crashing whenever I try to make a payment”)
- support team — Negative (evidence: “The support team has not responded”)

## Interpretation limitations

Sarcasm, slang, abbreviations, emoji, negation, mixed opinions, and missing conversation context can affect classification. Confidence is the model's self-assessment, not a calibrated probability. The 200-row subset is dominated by Airbnb guest experiences and is not representative of every Airbnb market or every public social-media discussion. It is also historical and city-specific (Albany), so the aggregate should not be generalized to the global Airbnb platform.

Potential emerging topics are based on earlier-versus-later halves of timestamped posts and are descriptive only, not evidence of a causal increase or platform-wide trend. Theme names may vary because the model provides short free-text themes; case and whitespace are normalized for aggregation.

Prompts, raw model responses, JSON results, the manual-review findings, and all generated charts should be included in the final submission. Credit Inside Airbnb in the report and bibliography as required by the CC BY 4.0 license.
