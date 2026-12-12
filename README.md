# RFgeneration

RFgeneration generates functional interior layouts from a natural-language scene description. The pipeline extracts user requirements, generates hierarchical object constraints, optimizes primary, secondary and tertiary objects, repairs the layout and validates the final geometry.

- [Paper](https://arxiv.org/abs/2501.04648)

## Environment

Create a Python 3.10.0 environment from the project root, then install the
fully pinned dependencies from `requirements.txt`:

```bash
conda create -n RFgeneration python=3.10.0 pip
conda activate RFgeneration
python -m pip install -r requirements.txt
```

To use the notebook, register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name RFgeneration --display-name RFgeneration
```

The application directly depends on NumPy, SciPy, Matplotlib, Shapely,
Requests, the OpenAI Python SDK and python-dotenv. IPykernel is included for
`demo.ipynb`. `requirements.txt` is a complete lock containing both the eight
direct dependencies and their transitive dependency closure. All 58 packages
are pinned to versions verified with CPython 3.10.0 on Linux x86_64.

## API configuration

Create `hidden.env` in the project root:

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
```

`OPENAI_BASE_URL` is optional. Use it only for an OpenAI-compatible endpoint. Environment files are excluded by `.gitignore`; do not commit API credentials.

The API account must be active and have available billing or credits. A `429 billing_not_active` response indicates an account configuration issue rather than a code error.

## Run

Edit `scene_descriptor` near the beginning of either entry point.

Run the Python pipeline:

```bash
cd Scene_Synthesis
python run.py
```

For interactive execution, open:

```text
Scene_Synthesis/demo.ipynb
```

The notebook and `run.py` execute the same pipeline:

1. Analyze the scene description.
2. Extract required functional zones, objects and relations.
3. Generate room geometry and fixed features.
4. Generate and optimize primary objects.
5. Generate and optimize secondary objects.
6. Generate and optimize tertiary objects.
7. Repair overlaps and out-of-bounds geometry.
8. Report OOR, OOB, pathway cost and floor-occupancy metrics.

## Project structure

```text
RFgeneration/
├── hidden.env
├── requirements.txt
└── Scene_Synthesis/
    ├── demo.ipynb
    ├── run.py
    ├── Setup_Functions.py
    ├── Class_Structures.py
    ├── Individual.py
    ├── InterObject.py
    ├── Global.py
    ├── Global_Details.py
    ├── Tertiary.py
    ├── Metrics.py
    ├── BlankConstraints/
    └── optimizer/
        ├── primary_planner.py
        ├── secondary_planner.py
        ├── staged_planner.py
        ├── primary_repair.py
        ├── secondary_repair.py
        ├── repair_replanner.py
        ├── geometry_repair.py
        └── constraint_metadata.json
```

`BlankConstraints/` contains function descriptions and fixed embedded retrieval cards. `optimizer/` contains constraint planning, staged optimization, replanning and final geometry repair.
