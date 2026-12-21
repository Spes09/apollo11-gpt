# Movie Recommender: Design

Status: draft for approval. Team of two, one month, minimal cost.

## Intent and why

A public web app where a visitor names a few movies they like and gets back a short list of recommendations, each with a plain reason for why it was picked. The reason is what sets it apart from a generic "you might also like" list. The project is meant for real users (friends, classmates, anyone given the link), and it should cost close to nothing to run.

## Goals

- A live app that strangers can open from a link and use without an account.
- 5 to 10 recommendations per visit, each with a reason that is true to how the pick was made.
- Useful results from very little input (a visitor who names 3 to 5 movies).
- A thumbs up/down on each recommendation, saved, so the team can see whether the picks and reasons land with real people.
- Running cost at or near zero.

## Non-goals

- User accounts, logins, or saved taste profiles. Each visit starts fresh.
- Live or constantly refreshed movie data.
- Scaling beyond tens to a few hundred users.
- Charging money or any commercial use.

## Anti-goals

- Reasons that sound good but are not what actually drove the pick. A wrong reason is worse than no reason.
- A recommender that only works for people with long rating histories.
- A surprise bill from a paid API or hosting plan.

## Constraints

- One month, two people.
- Minimal cost: free-tier hosting and storage, no paid per-visit services.
- Public dataset only (MovieLens is the leading candidate). Its license is for non-commercial use; check the current terms before launch.
- Free tiers may sleep when idle and have traffic and storage caps. This is a known limit, accepted.

## Approaches considered

**A. Similarity-based, evidence as the reason (chosen).** Recommend movies similar to the visitor's picks using ratings plus genres, tags, and cast/director. The reason is the evidence itself, for example "shares the genres X and Y and the director Z with *Movie*." Works with few inputs, the explanation is always faithful, and everything heavy can be computed offline. Trade-off: likely less accurate than learned models, and less modeling depth.

**B. Learned model (matrix factorization or neural) with an explanation added afterward.** Better offline accuracy and more modeling depth. But the reason only approximates what the model did, and visitors with few movies are harder to serve.

**C. A or B for picking, with an LLM writing the reason.** Reads naturally, but costs money per visitor, adds latency, and risks stating things that were not the real reason. Dropped because of the cost requirement.

Chosen: A. B can be added later as an experiment and compared against A using the feedback data.

## Design

### Data and recommender (data scientist)

- Build movie-to-movie similarity offline on a laptop from the public dataset, combining rating-based similarity with content features (genres, tags, cast, director).
- For each similar pair, store the evidence that makes them similar (which shared genres, tags, people), so a reason can be generated from facts rather than guessed.
- Handle cold start: with only a few liked movies as input, combine the neighbors of each into one ranked list.
- Produce a compact file (or small tables) that the live app loads. The server never trains or runs a heavy model.
- Evaluate offline first (do held-out ratings get recommended?), then with the thumbs up/down data once real users arrive.

### App (all-rounder)

- A lightweight web app: the visitor searches for and picks around 5 to 10 movies, then sees recommendations.
- Each recommendation shows the movie, the reason, and thumbs up/down.
- Reasons come from templates filled with the stored evidence, so they cost nothing and are always accurate.
- Feedback is saved to a free-tier database or a simple file/spreadsheet at this scale.
- Hosted on a free tier with a public link.

### The agreement between the two

The interface between the halves is small: given a list of movie IDs, return a ranked list of movie IDs, each with its evidence. Agree on this in week one so both sides can work in parallel; the all-rounder can stub it with fake data until the real recommender is ready.

## Suggested timeline (a proposal, not a decision)

- Week 1: pick the dataset, agree on the interface, first baseline recommender, app skeleton with stubbed results.
- Week 2: real recommender wired in, reasons from evidence, search and pick flow working.
- Week 3: deploy to the free tier, feedback saved, first users.
- Week 4: read the feedback, tune the recommender, fix what real users hit, write up results.

## Decided by the team

- Public dataset, minimal cost, real users, one month, two people.
- Approach A.
- No accounts or saved profiles.

## My calls, open to change

- MovieLens as the dataset (other public ones would work).
- Scale target of tens to a few hundred users.
- 5 to 10 movies as visitor input and 5 to 10 recommendations as output.
- Template-based reasons, with no LLM.
- The week-by-week timeline.

## Open item

MovieLens has ratings, genres, and user-made tags, but as far as I know it does not include cast or director. If the reasons should mention people, those would need to come from another free source (for example TMDB's free API, which has its own terms and requires credit). Without it, reasons rest on genres and tags. Decide in week 1.

## Left to the builders

- Choice of web framework, language, and free hosting provider.
- Exact similarity method and how to weigh ratings versus content features.
- Wording of the reason templates.
- Where feedback is stored.
- How to measure success offline before users arrive.
