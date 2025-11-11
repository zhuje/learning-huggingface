# Learning HuggingFace 
<b> Purpose </b>
To understand how to use HuggingFace to do different types of text analysis using provided models.

```
# create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# install dependencies 
pip install -r requirements.txt

# run application
python main.py

# exit virtual environment 
deactivate
```

## Development 

### Multiple Choose CLI
https://stackoverflow.com/questions/37565793/how-to-let-the-user-select-an-input-from-a-finite-list

### Datacamp Tutorial 
https://campus.datacamp.com/courses/working-with-hugging-face

### requirements.txt 
```
pip freeze > requirements.txt
```

Questions 
- does running `pip freeze > requirements.txt` remove unncessary imports?
- Are the models running in the background? Do we need to stop them?