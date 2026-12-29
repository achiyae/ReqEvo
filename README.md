# ReqEvo

ReqEvo provides a dataset of requirements evolution and a tool that helps to extand this dataset with further domains.

## Artifacts

The repo provides some kinds of artifacts:

1. JSON: requirements versions comparison in a json format, located in `outputs\` directory
2. Final HTML reports: static HTML files of the requirements analysis, located in `final_reports\` directory
3. HTML reports: dynamic HTML files that can be used only while running the code and allow the user to give some feedback on the analysis, located in `reports\` directory

## How to Extand\Edit the Dataset?

1. Clone the repo.
2. Create a virtual environment: `python -m venv venv`
3. Activate the virtual environment: `venv\Scripts\activate`
4. Install the requirements: `pip install -r requirements.txt`
5. Add `.env` file to the root directory of the repo with a valid OpenAI API key. You can get one from [here](https://platform.openai.com/account/api-keys). E.g.:

```
OPENAI_API_KEY=sk-...
```

6. Run `python main.py <reviewer_name>` and follow the steps in the terminal:
   - In order to add a new domain, type "N" and provide a git file URL.
   - In order to edit an already exsiting one, type "R" and enter the name of the domain you would like to review.
7. In both cases, an HTML editable report will appear. You can provide some feedback and submit it.
   There is a button for submitting the feedback during the process that allows some iterations of re-analysis, and another button to approve the analysis that generates a final HTML report when you finish.

## Change Coverage

Every line that differs between two consecutive versions, blank and whitespace-only lines included, appears in at least one diff of the JSON and HTML artifacts. Each JSON diff lists the lines it accounts for in `old_version.changed_lines` and `new_version.changed_lines`.

- Audit saved artifacts: `python verify_coverage.py` (artifacts created before `changed_lines` existed are reported as missing until regenerated).
- Run the tests: `python -m unittest discover tests` (takes a few minutes).

## Analyze Dataset

You can analyze the dataset using the `analyze_dataset.py` script.

Run `python analyze_dataset.py <reviewer_name>`.
