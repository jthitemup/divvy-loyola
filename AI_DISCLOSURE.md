# AI usage disclosure

**Tool used:** Claude (Anthropic), through the Claude app, throughout the project (Nov 3 to Nov 30, 2026).

## What the AI did
- Researched and compared the starter problems and checked that the data sources were real and current (Divvy trip files, GBFS live feed, CTA Bus Tracker terms).
- Wrote the code: the data exploration notebook (01), the demand model notebook (02), the empty-risk model notebook (03), the live collector, the live scorer, the RSS and Discord alerts, the GitHub Actions workflows, and the web app.
- Drafted the check-in documents (1 to 3), the screen mockups, this README, the privacy policy and the extra credit claims.
- Diagnosed problems, such as GitHub's unreliable 15-minute schedule and a notebook that ran out of memory in Colab, and proposed the fixes.

## What the team did
Jonathan Afari Takyi, Nick Zureikat and Daniel Messeh worked on every part together. We chose to use AI to work faster and more accurately, because we wanted a strong, working app.

- Chose the problem and the app path, and approved each design decision.
- Created and owns the GitHub repository and turned on GitHub Pages; set up the accounts and secrets (Discord webhook).
- Ran the notebooks in Google Colab and reviewed the results.
- Reviewed and edited every document before submission, and prepared and gave the presentation.


## How we checked the AI's work
- Every number in our documents comes from code output in the notebooks or from a cited source, not from the AI's memory.
- Every model is graded only on later days it never saw (time-based split) and compared with simple rules it must beat.
- We opened the app on our own phones and checked it against the live Divvy feed.
- Where results were weak (the demand model beats a simple average by only about 3%), we report that rather than hide it.
