# RFgeneration

RFgeneration generates indoor furniture layouts from a natural-language room description.

## Download

Clone the repository and enter the project directory:

```bash
git clone https://github.com/Warangeju/RFgeneration.git
cd RFgeneration
```

## Environment

Create and activate the Conda environment:

```bash
conda create -n RFgeneration python=3.10 pip
conda activate RFgeneration
pip install -r requirements.txt
```

## API Key

Create `hidden.env` in the project root:

```env
OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
OPENAI_BASE_URL="https://api.openai.com/v1"
```

`OPENAI_BASE_URL` is optional when using the official OpenAI endpoint.

## Run

Edit `scene_descriptor` in `Scene_Synthesis/run.py` or `Scene_Synthesis/run.ipynb` with the desired room description.

Run the Python script:

```bash
cd Scene_Synthesis
python run.py
```

To inspect intermediate generation, constraint and optimization results, open and run the notebook cell by cell:

```text
Scene_Synthesis/run.ipynb
```
