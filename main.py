from transformers import pipeline
import inquirer

user_input = ""

# List of pipeline available during user selection
pipelines = [
    inquirer.List(
        "pipeline",
        message="What pipeline do you need?",
        choices=[
            "sentiment",
            "grammar",
            "question natural language interference",
            "categorize",
            "summarize",
            "EXIT",
        ],
    ),
]


def sentiment_pipeline():
    output = pipeline(
        task="sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    )(user_input)
    description = "Text is associated with either a POSITIVE or NEGATIVE sentiment, the number represents the strength of the sentiment association."
    return output, description


def grammar_pipeline():
    output = pipeline(
        task="text-classification", model="abdulmatinomotoso/English_Grammar_Checker"
    )(user_input)
    description = "Grammar checking where LABEL_0 is bad grammar and LABEL_1 is good grammar, the number represents how strongly the text associated with the label."
    return output, description


def qnli_pipeline():
    output = pipeline(
        task="text-classification", model="cross-encoder/qnli-electra-base"
    )(user_input)
    description = "The Question Natural Lanuguage Inference pipeline checks if there is enough information for answer the question. Format should be 'question, answer'. The 'score' close to 1 means there is enough information to answer the question"
    return output, description


def grocery_categorize():
    categories = ["fruit", "vegetable", "neither"]
    user_input = input(
        "Enter types of food and they will be categorized as either 'fruit', 'vegetable', or 'niether':    "
    )
    if user_input == "exit":
        return

    output = pipeline(
        task="zero-shot-classification", model="facebook/bart-large-mnli"
    )(user_input, categories)
    description = "Categoziation pipleine will categorize the given input as either fruit, vegetable or neither with a number to associate how strongly each label is associated."
    return output, description


def summarize_pipeline():
    min_tokens = 1
    max_tokens = 30
    description = f"This pipeline will summarize text with the paramaters min token {min_tokens} and max token {max_tokens}."
    output = pipeline(
        task="summarization",
        model="cnicu/t5-small-booksum",
        min_new_tokens=min_tokens,
        max_new_tokens=max_tokens,
    )(user_input)
    return output, description


# dictionary to fetch pipeline after user selection
operations_dict = {
    "sentiment": sentiment_pipeline,
    "grammar": grammar_pipeline,
    "question natural language interference": qnli_pipeline,
    "categorize": grocery_categorize,
    "summarize": summarize_pipeline,
}

while True:
    selection = inquirer.prompt(pipelines)
    print(f"You selected {selection["pipeline"]}")

    operation = selection["pipeline"]

    if operation == "EXIT":
        break

    # use dictionary to access pipeline operation
    if operation == "categorize":
        output = operations_dict[operation]()
    else:
        user_input = input(
            "Enter text to analyze  OR type 'exit' to end the session:    "
        )
        if user_input == "exit":
            break
        output, description = operations_dict[operation]()

    print(f"\nUser input:    {user_input}\n")
    print(f"\nAnalysis from {operation} pipeline:    {output}\n")
    print(f"Description of {operation} pipeline :    {description}\n")
