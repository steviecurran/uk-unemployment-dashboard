#!/usr/bin/env python3

from pathlib import Path
from shutil import get_terminal_size
import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
warnings.simplefilter(action="ignore", category=FutureWarning)

pd.set_option("display.width", get_terminal_size(fallback=(120, 40))[0])
pd.set_option("display.max_columns", None)

# ---------------------------------------------------------------------
# Repository paths
# ---------------------------------------------------------------------
# app/app.py -> repository root is one directory above app/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ASSETS_DIR = PROJECT_ROOT / "assets"
IMAGES_DIR = ASSETS_DIR / "images"


def first_existing(*paths, required=True):
    """Return the first existing path, with a useful error if none exist."""
    candidates = [Path(path) for path in paths]
    for path in candidates:
        if path.exists():
            return path

    if required:
        tried = "\n".join(f"  - {path}" for path in candidates)
        raise FileNotFoundError(
            "Required project file was not found. Tried:\n" + tried
        )
    return None


def read_csv_with_schema(path, required_columns, skiprows_options=(0,)):
    """Read a CSV while tolerating old exported-header rows."""
    last_error = None
    for skiprows in skiprows_options:
        try:
            frame = pd.read_csv(path, skiprows=skiprows)
        except Exception as error:
            last_error = error
            continue

        if set(required_columns).issubset(frame.columns):
            return frame

    raise ValueError(
        f"{path.name} does not contain the expected columns "
        f"{sorted(required_columns)}."
    ) from last_error


def clean_numeric_series(series):
    """Convert legacy CSV number strings such as '1,234' to numeric values."""
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("\u00a0", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


REGIONS = [
    "North East", "North West", "Yorkshire and the Humber", "East Midlands",
    "West Midlands", "East", "London", "South East", "South West", "Wales",
    "Scotland", "Northern Ireland", "Unknown",
]


# ---------------------------------------------------------------------
# Regional claimant data
# ---------------------------------------------------------------------
REGIONAL_CLAIMANT_FILE = first_existing(
    PROCESSED_DIR / "regional_claimant_counts.csv",
    DATA_DIR / "2-Region.csv",          # legacy layout
    PROJECT_ROOT / "2-Region.csv",      # legacy layout
)

reg = read_csv_with_schema(
    REGIONAL_CLAIMANT_FILE,
    required_columns={"Month"},
    skiprows_options=(0, 5),
)


def date_fix(data):
    data = data.copy()
    data["Date"] = data["Month"]
    data[["Month", "Year"]] = data["Month"].str.split(pat=" ", expand=True)
    data.insert(1, "Year", data.pop("Year"))
    data.insert(2, "Month", data.pop("Month"))
    data["date"] = pd.to_datetime(data["Date"])
    data.insert(3, "date", data.pop("date"))
    return data


df = date_fix(reg)

# Legacy claimant tables can contain comma-formatted numbers. Ensure all
# regional claimant columns are genuinely numeric before aggregation.
for column in REGIONS:
    if column in df.columns:
        df[column] = clean_numeric_series(df[column])

f = "Year"
dates = df[f].unique()
pd.to_datetime(df[f], format="%Y").dt.strftime("%Y")
months = df["Month"].unique()


# ---------------------------------------------------------------------
# Geographic boundaries
# ---------------------------------------------------------------------
# The original dashboard needs BOTH regional and local-authority boundaries.
REGION_GEOJSON_FILE = first_existing(
    RAW_DIR / "uk_regions.geojson",
    DATA_DIR / "uk_regions.geojson",
    PROJECT_ROOT / "uk_regions.geojson",
    required=False,
)

region = "rgn19nm"
fr = f"properties.{region}"

if REGION_GEOJSON_FILE is not None:
    with REGION_GEOJSON_FILE.open("r", encoding="utf-8-sig") as fobj:
        Regions = json.load(fobj)
else:
    # Keep the rest of the dashboard usable and show a message in the
    # regional-map panel. Add data/raw/uk_regions.geojson to restore it.
    Regions = None


LOCAL_AUTHORITY_GEOJSON_FILE = first_existing(
    RAW_DIR / "local_authority_boundaries.geojson",
    DATA_DIR / "Local_Authority_Districts_(December_2021)_GB_BFC.json",
    PROJECT_ROOT / "Local_Authority_Districts_(December_2021)_GB_BFC.json",
)

region = "LAD21NM"
fl = f"properties.{region}"

with LOCAL_AUTHORITY_GEOJSON_FILE.open("r", encoding="utf-8-sig") as fobj:
    Local_authorities = json.load(fobj)

arr = []
for i in range(len(Local_authorities["features"])):
    la_name = Local_authorities["features"][i]["properties"][region]
    Local_authorities["features"][i]["id"] = la_name
    arr.append([la_name, i])

la = pd.DataFrame(arr, columns=["Local Authority", "Code"])


# ---------------------------------------------------------------------
# Local-authority claimant data
# ---------------------------------------------------------------------
LOCAL_AUTHORITY_CLAIMANT_FILE = first_existing(
    PROCESSED_DIR / "local_authority_claimant_counts.csv",
    DATA_DIR / "5-Local_Authority.csv",
    PROJECT_ROOT / "5-Local_Authority.csv",
)

local_columns = [
    "Local Authority",
    "2017", "2018", "2019", "2020", "2021", "2022",
    "2017_u25", "2018_u25", "2019_u25", "2020_u25", "2021_u25", "2022_u25",
]


def load_local_authority_claimants(path):
    # First support a genuinely processed CSV with clean column names.
    try:
        clean = pd.read_csv(path)
        if set(local_columns).issubset(clean.columns):
            return clean
    except Exception:
        pass

    # Then support the original exported DWP table format.
    return pd.read_csv(
        path,
        skiprows=6,
        names=local_columns,
        header=0,
    )


auth = load_local_authority_claimants(LOCAL_AUTHORITY_CLAIMANT_FILE)

years = ["2017", "2018", "2019", "2020", "2021", "2022"]

for y in years:
    u25 = f"{y}_u25"
    o24 = f"{y}_o24"
    auth[u25] = clean_numeric_series(auth[u25])
    auth[y] = clean_numeric_series(auth[y])
    auth.dropna(subset=[u25, y], inplace=True)
    auth[o24] = auth[y].astype(int) - auth[u25].astype(int)

auth_all = auth[["Local Authority", *years]].copy()
auth_u25 = auth[["Local Authority", *[f"{y}_u25" for y in years]]].copy()
auth_u25.columns = [col.replace("_u25", "") for col in auth_u25.columns]
auth_o24 = auth[["Local Authority", *[f"{y}_o24" for y in years]]].copy()
auth_o24.columns = [col.replace("_o24", "") for col in auth_o24.columns]

dfm = pd.merge(la, auth_all, on=["Local Authority"], how="left")
dfm["Code"] = dfm["Code"].astype(int)


# ---------------------------------------------------------------------
# Population data: England and Wales
# ---------------------------------------------------------------------
ENGLAND_WALES_POPULATION_FILE = first_existing(
    RAW_DIR / "england_wales_population.csv",
    DATA_DIR / "myebtablesenglandwales20112023-MYEB1.csv",
    PROJECT_ROOT / "myebtablesenglandwales20112023-MYEB1.csv",
)

population_columns = [
    "population_2017", "population_2018", "population_2019",
    "population_2020", "population_2021", "population_2022",
    "population_2023",
]


def load_england_wales_population(path):
    """Support either the original ONS export or a cleaned ons2data.csv."""
    attempts = []
    for skiprows in (0, 1):
        try:
            frame = pd.read_csv(path, skiprows=skiprows)
            attempts.append(frame)
        except Exception:
            continue

    for frame in attempts:
        if "Local Authority" in frame.columns and "laname23" not in frame.columns:
            frame = frame.rename(columns={"Local Authority": "laname23"})

        if "laname23" in frame.columns and set(population_columns).issubset(frame.columns):
            return frame

    raise ValueError(
        f"{path.name} is not in the expected England/Wales population format. "
        "It needs a 'laname23' (or 'Local Authority') column and "
        "population_2017 ... population_2023 columns."
    )


ew = load_england_wales_population(ENGLAND_WALES_POPULATION_FILE)
ew.replace(",", "", regex=True, inplace=True)

reg_disc = {
    "Bournemouth Christchurch and Poole": "Bournemouth, Christchurch and Poole",
    "Bristol City of": "Bristol, City of",
    "Herefordshire County of": "Herefordshire, County of",
    "North Yorkshire": "Redcar and Cleveland",
    "Kingston upon Hull City of": "Kingston upon Hull, City of",
}
ew = ew.replace(reg_disc)


def mismatched(name, rows):
    # Preserves the original project's council aggregation logic.
    sum_dict = {"Local Authority": name, "Code": "999"}
    new = pd.DataFrame()
    for i, row_name in enumerate(rows):
        row = dfm[dfm["Local Authority"] == row_name]
        new = pd.concat([row, new], ignore_index=True)
        sum_dict.update({years[i]: new[years[i]].sum()})
    return pd.DataFrame(sum_dict, index=[0])


cumb = mismatched(
    "Cumberland",
    ["Barrow-in-Furness", "South Lakeland", "Copeland", "Allerdale", "Eden", "Carlisle"],
)
som = mismatched("Somerset", ["South Somerset", "Somerset West and Taunton"])

for p in population_columns:
    ew[p] = pd.to_numeric(ew[p], errors="coerce")

tmp = ew.groupby("laname23")[population_columns].sum()
tmp["Local Authority"] = tmp.index
tmp = tmp[["Local Authority", *population_columns]]

ew = pd.merge(tmp, dfm, on=["Local Authority"], how="outer")
ew = (
    cumb.set_index("Local Authority")
    .combine_first(ew.set_index("Local Authority"))
    .reset_index()
)
ew = (
    som.set_index("Local Authority")
    .combine_first(ew.set_index("Local Authority"))
    .reset_index()
)


# ---------------------------------------------------------------------
# Population data: Scotland
# ---------------------------------------------------------------------
SCOTLAND_POPULATION_FILE = first_existing(
    RAW_DIR / "uk_population_timeseries.csv",
    DATA_DIR / "mid-year-population-estimates-time-series-data-Table1.csv",
    PROJECT_ROOT / "mid-year-population-estimates-time-series-data-Table1.csv",
)


def load_scotland_population(path):
    required = {"Area name", "Sex", "Year", "All Ages"}
    frame = read_csv_with_schema(path, required, skiprows_options=(0, 5))
    return frame[["Area name", "Sex", "Year", "All Ages"]].copy()


s = load_scotland_population(SCOTLAND_POPULATION_FILE)
s = s[s["Sex"] == "Persons"].copy()
s.replace(",", "", regex=True, inplace=True)
s["All Ages"] = pd.to_numeric(s["All Ages"], errors="coerce")
s["Year"] = pd.to_numeric(s["Year"], errors="coerce")
s.dropna(subset=["All Ages", "Year"], inplace=True)
s["All Ages"] = s["All Ages"].astype(int)
s["Year"] = s["Year"].astype(int)
s = s.rename(columns={"Area name": "Local Authority"})
s = s[s["Year"] >= 2017]

s_all = pd.DataFrame(columns=["Local Authority"])

for y in years:
    subset = s[s["Year"] == int(y)].copy()
    if subset.empty:
        continue
    yr = int(subset["Year"].iloc[0])
    new_name = f"population_{yr}"
    subset = subset.rename(columns={"All Ages": new_name})
    subset = subset.drop(columns=["Year", "Sex"])
    s_all = pd.merge(s_all, subset, on="Local Authority", how="outer")
    s_all = s_all.drop_duplicates(subset=["Local Authority"], keep="last")

sew = (
    s_all.set_index("Local Authority")
    .combine_first(ew.set_index("Local Authority"))
    .reset_index()
)

c1 = sew["Local Authority"].unique()
Clist = c1.tolist()

togo = [
    "Barrow-in-Furness", "South Lakeland", "Copeland", "Allerdale",
    "Eden", "Carlisle", "South Somerset", "Somerset West and Taunton",
]
for item in togo:
    if item in Clist:
        Clist.remove(item)

# Lightweight startup diagnostics: useful if a future data refresh changes schema.
regional_non_null = {
    column: int(df[column].notna().sum())
    for column in REGIONS
    if column in df.columns
}
print("Regional claimant rows:", len(df))
print("Regional numeric data:", regional_non_null)
print("Local-authority claimant rows:", len(auth))
print("Local-authority rows matched to map:", int(dfm[years].notna().any(axis=1).sum()))

font_size = 16
################################## ONTO DASHBOARD #######################################
import dash
from dash import Dash, html, dcc, Input, Output, ctx, State, dash_table
import plotly.graph_objects as go
import plotly.express as px
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output, State
from plotly.subplots import make_subplots # FOR SECONDARY AXIS
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
from dash.exceptions import PreventUpdate


app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.config.suppress_callback_exceptions = True
server = app.server

width = "20rem"
SIDEBAR_STYLE = {"position": "fixed","top": 0,"left": 0,"bottom": 0,"width": width,
                 "padding": "2rem 1rem","background-color": "black",  "color": "white"}

CONTENT_STYLE = {"margin-left": width, "margin-right": "0rem", "padding": "2rem 1rem",
                 "background-color": "black", "color": "white"}

sidebar = html.Div([
    html.P("UK Unemployment Figures 2013 - 2022",
           style={'font-family':'Poppins','color': 'white',
                  'font-weight':'bold','fontSize': 24,'textAlign':'center'}),
    
    html.Br(),

    
    dbc.Nav(
        [
            dbc.NavLink("By region", href="/", active="exact",
                        style={"background-color": "rgb(192, 192, 192)",
                               'width': '48%', 'margin-left': '80px', 'margin-right':'0px',
                               'justify':'center', 'align':'center', # do nothing
                               'font-weight':'bold','color':'black','fontSize': 16}),
        
            html.Br(),
            dbc.NavLink("By council", href="/p2", active="exact",
                        style={"background-color": "rgb(192, 192, 192)",
                               'width': '48%', 'margin-left': '80px', 'margin-right': '0px',
                               'font-weight':'bold','color': 'black','fontSize': 16}),
            html.Br(),
            dbc.NavLink("Comparisons", href="/p3", active="exact",
                        style={"background-color": "rgb(192, 192, 192)",
                               'width': '48%', 'margin-left': '80px', 'margin-right': '0px',
                               'font-weight':'bold','color': 'black','fontSize': 16}),
        ],
            vertical=True,
            pills=False, # True hides inactive
        ),
    
    html.Br(),
    html.P("Start and end years",style={'font-weight':'bold','margin-left': '70px'}), 
    html.Div(   # SO DROPDOWNS IN SAME ROW
        className="row",children=[
            html.Div(className='three columns', children=[
                dcc.Dropdown(
                    dates,
                    dates.min(),
                    id='year-drop1',
                    style={'color': 'black', 'font-weight':'bold','margin-left': '20px'},
                )], style=dict(width='45%')),
            
            html.Div(className='three columns', children=[
                dcc.Dropdown(
                    dates,
                    dates.max(),
                    id='year-drop2',
                    style={'color': 'black','font-weight':'bold','margin-left': '10px'},
                )], style=dict(width='40%')),
        ], style=dict(display='flex')
    ), # CLOSING DROPDOWNS
    html.Br(),html.Br(),
    dcc.Checklist(
        ['Show monthtly data'], 
        id='month_check',
        inputStyle={'margin-left': '0px', 'margin-right': '10px',
                    'font-weight':'bold','color': 'white','fontSize': 14}
        ),
    html.Br(),
    html.P("Start and end months",style={'font-weight':'bold','margin-left': '65px'}), 
    html.Div(   # SO DROPDOWNS IN SAME ROW
        className="row",children=[
            html.Div(className='three columns', children=[
                dcc.Dropdown(
                    months,
                    "January",
                    id='month-drop1',
                    style={'color': 'black', 'font-weight':'bold','margin-left': '20px'},
                )], style=dict(width='45%')),
            
            html.Div(className='three columns', children=[
                dcc.Dropdown(
                    months,
                    "January",
                    id='month-drop2',
                    style={'color': 'black','font-weight':'bold','margin-left': '10px'},
                )], style=dict(width='40%')),
        ], style=dict(display='flex')
    ), # CLOSING DROPDOWNS
    html.Br(),#html.Br(),
    
], style=dict(SIDEBAR_STYLE), 
)

#content = html.Div([html.Br(),
content = html.Div(id="page-content", style=CONTENT_STYLE)
app.layout = html.Div([dcc.Location(id="url"),sidebar,content])
@app.callback(Output("page-content", "children"),[Input("url", "pathname")]) # MORE PAGES

def render_page_content(pathname):
    if pathname == "/":
        return html.Div([   

      dbc.Row(children =[
          dcc.Graph(id='UK_map', style={'width': '40%'}),
          
          dbc.Col(children =[
              html.Div(id='textarea1',style={'width': '80%','fontSize': 20,'font-weight':'bold'}),
              html.Div(id='textarea2',style={'width': '80%','fontSize': 20,'font-weight':'bold'}),
              dcc.Graph(id='donut1', style={'width': '60%'}),
          ],class_name='tight-col'),
      ],class_name='tight-row'),          
                    
    dcc.Graph(id='plot1', style={'width': '100%'}), 

    dcc.Checklist(
        ['Show total [whole UK]'], 
        id='total_check',
        inputStyle={'margin-left': '0px', 'margin-right': '10px',
                    'font-weight':'bold','color': 'white','fontSize': 14}
        ),
                             
])
    elif pathname == "/p2":
        return html.Div([
            dbc.Row(children =[
                dcc.Graph(id='councils', style={'width': '40%'}),

            dbc.Col(children =[
              html.Div(id='textarea3',style={'width': '80%','fontSize': 20,'font-weight':'bold'}),
              html.Div(id='textarea4',style={'width': '80%','fontSize': 16}),
              dcc.Graph(id='modal1', style={'width': '50%'}), 
              ],class_name='tight-col'),
      ],class_name='tight-row'),
            html.Br(), #html.Br(),
            dcc.Graph(id='table1'),
                            
            html.Br(),html.Br(),
                      ]
                        )

    elif pathname == "/p3":
        return html.Div([
            dbc.Row(children =[
                dcc.Graph(id='councils2', style={'width': '40%','height': '100%'}),
                dbc.Col(children =[
                    html.Div(id='textarea5',style={'width': '80%','fontSize': 20,'font-weight':'bold'}),
                    html.Div(id='textarea6',style={'width': '80%','fontSize': 16}),
                    #html.Br(),
                html.Hr(style={'borderWidth': "0.3vh", "width": "60%", "backgroundColor": "#AB87FF",
                               "opacity": "unset", "opacity":"1"}),
                html.Div(id='textarea7',style={'width': '80%','fontSize': 18}),
                html.Hr(style={'borderWidth': "0.3vh", "width": "60%", "backgroundColor": "#AB87FF",
                           "opacity": "unset", "opacity":"1"}),
                dcc.Graph(id='modal2', style={'width': '50%'}), 
            ],class_name='tight-col'),
            ],class_name='tight-row'),
            
            dbc.Row(children =[
            dbc.Col(children =[
                html.Br(),
                html.P("Compare two councils",style={'font-weight':'bold','margin-left': '10px',
                                                 'margin-top': '0px'}),
                html.Div([
                    "Confidence interval [%]",
                    html.P(),
                    dcc.Slider(
                        90,99.99,0.01,
                        id='slider',
                        marks = {
                            90: {'label': '90', 'style': {'color': 'white'}},
                            95: {'label': '95', 'style': {'color': 'white'}},
                            99: {'label': '99', 'style': {'color': 'white'}},
                            99.9: {'label': '99.9', 'style': {'color': 'white'}},    
                        },
                        value=95,
                        allow_direct_input=False,
                    ),
                ], style={'width': "360px",'margin-left': '20px'},
                     ),
                html.Br(),
                html.Div(  
                className="row",children=[
                    html.Div(className='three columns', children=[
                        dcc.Dropdown(
                            Clist,
                            "Aberdeen City", 
                            id='coun1',
                            style={'color': 'black', 'font-weight':'bold','margin-left': '20px'},
                )], style=dict(width='30%')),
            
                    html.Div(className='three columns', children=[
                        dcc.Dropdown(
                            Clist,
                            "Aberdeen City", 
                            id='coun2',
                            style={'color': 'black','font-weight':'bold','margin-left': '10px'},
                        )], style=dict(width='30%')),
                ], style=dict(display='flex')
            ), # CLOSING DROPDOWNS
            html.Br(),html.Br(),
                ], style={'width': '30%', 'margin-left': '0px'}),
            
                html.Br(),
            dbc.Col(children =[
                html.Br(),
                html.Div(id='text0',style={'width': '100%','fontSize': 16,'font-weight':'bold'}),
                html.P(),
                html.Div(id='text1',style={'width': '100%','fontSize': 16}),
                html.Div(id='text2',style={'width': '100%','fontSize': 16}),
                html.Br(),
                html.Div(id='text3',style={'width': '100%','fontSize': 16}),
                html.Div(id='text4',style={'width': '100%','fontSize': 16}),
            ], style={'width': '90%', 'margin-left': '-160px'}
                    ),
            ]),

            dbc.Row(children =[
                html.P("Rank councils by claimant percentage",
               style={'font-weight':'bold','margin-left': '10px','margin-top': '0px'}),
                html.Div([
                    "Start claimant percentage range",
                    html.P(),
                    dcc.Slider(
                        0.1,6,0.1,
                        id='slider2',
                        marks = {
                            1: {'label': '1', 'style': {'color': 'white'}},
                            2: {'label': '2', 'style': {'color': 'white'}},
                            3: {'label': '3', 'style': {'color': 'white'}},
                            4: {'label': '4', 'style': {'color': 'white'}},
                            5: {'label': '5', 'style': {'color': 'white'}},
                        },
                        value=0.1,
                         allow_direct_input=False,
                    ),
                
                "Number to show",
                    html.P(),
                    dcc.Slider(
                        10,len(sew),1,
                        id='slider3',
                        marks = {
                            10: {'label': '10', 'style': {'color': 'white'}},
                            50: {'label': '50', 'style': {'color': 'white'}},
                            100: {'label': '100', 'style': {'color': 'white'}},
                            200: {'label': '200', 'style': {'color': 'white'}},
                            len(sew): {'label': 'all', 'style': {'color': 'white'}},
                        },
                        value=50,
                         allow_direct_input=False,
                    ),
                ], style={'width': "380px",'margin-left': '20px'},
                     ),
            dcc.Graph(id='error', style={'width': "380px",'margin-left': '-60px','margin-top': '-60px'}),
                
                ]), 
    html.Br(),
            
            dcc.Graph(id='bar', style={'width': '85%','overflowX':'scroll'}),
            
        ])
     
app.layout = html.Div([dcc.Location(id="url"),sidebar,content])

###################### CALLBACKS ######################
regions = REGIONS
#print(la) MATCH APART FROM 'Unknown'
@app.callback(
    Output('UK_map', 'figure'),
    Output('donut1', 'figure'),
    Output('plot1', 'figure'),
    Output('textarea1', 'children'),
    Output('textarea2', 'children'),
    Input('year-drop1', 'value'),
    Input('year-drop2', 'value'),
    Input('month_check', 'value'),
    Input('month-drop1', 'value'),
    Input('month-drop2', 'value'),  
    Input('total_check', 'value'),
)

def page1(year1,year2,month_check,month1,month2,total): #

    # Yearly mode groups by values such as "2013"; monthly mode groups by dates.
    para = 'Year'
    flag = 'year'
    form = '%Y'
    Date1 = str(year1)
    Date2 = str(year2)

    if month_check != None and month_check != []:
        m = ['January','February','March','April','May','June','July','August','September',
             'October','November','December']
        para = 'date'
        flag = 'month'
        form = '%Y-%m-%d'

        for i in range(0, len(m)):
            if month1 == m[i]:
                m1 = i + 1
            if month2 == m[i]:
                m2 = i + 1

        Date1 = "%s-%02d-01" %(year1, m1)
        Date2 = "%s-%02d-01" %(year2, m2)
    
    tmp = df.groupby([para]).sum(numeric_only=True)
    tmp['Date'] = pd.to_datetime(tmp.index,format=form)
    tmp['Total'] = tmp[regions].sum(axis=1)
    data=pd.melt(tmp, id_vars=['Date'], value_vars=regions) # TO PLOT ALL LINES AT ONCE
    data = data.rename(columns={'variable': 'Region', 'value': 'Number'})
    data['tmp'] = data['Date'].astype(str)
    data['Year'] = data['tmp'].str[:4]
            
    date1 = pd.to_datetime(Date1,format=form)
    date2 = pd.to_datetime(Date2,format=form)
    if date1 > date2:
        d1 = date1; date1 = date2; date2 = d1
        D1 = Date1; Date1 = Date2; Date2 = D1
    dfd = data[(data['Date'] >= date1) & (data['Date'] <= date2)]
    dfd = dfd.reset_index()
    
    dfl = dfd.groupby(['Region']).mean(numeric_only=True); 
    dfl['Region'] = dfl.index; del dfl['index']
    #dfl = dfl.rename(columns={'value': 'Ave'}); print(dfl) # Total not very useful
    #print(dfl)

    
    if Regions is not None:
        map_reg = px.choropleth_map(
            dfl, geojson=Regions, locations='Region', color='Number',
            featureidkey=fr, color_continuous_scale="rainbow",
            map_style="carto-positron",
            center={"lat": 55.09621, "lon": -3.5}, zoom=4.5,
            labels={'val': 'value'}
        )
        map_reg.update_layout(
            margin={"r":0,"t":0,"l":0,"b":0},
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(size=font_size),
            font_color="white"
        )
    else:
        map_reg = go.Figure()
        map_reg.update_layout(
            margin={"r":0,"t":0,"l":0,"b":0},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(size=font_size),
            font_color="white",
            xaxis={"visible": False},
            yaxis={"visible": False},
        )
        map_reg.add_annotation(
            text="Regional map unavailable:<br>add data/raw/uk_regions.geojson",
            x=0.5, y=0.5, xref="paper", yref="paper",
            showarrow=False, font=dict(color="white", size=16),
            align="center"
        )

    donut1 = go.Figure(data=[go.Pie(labels=dfl['Region'], values= round(dfl['Number'],0),
                                    sort=False, hole=.4)])

    donut1.update_traces(hoverinfo= 'label+percent', textinfo= 'value', #percent',
                        textfont_size=14, marker=dict(line=dict(color='#000000', width=2))) 
    
    donut1.update_layout(#width=650, height=450, # DECREASING height DECREASES VERTICAL SPACE!
                          width=550, height=450, # ABOVE TO BIG FOR http://steviecurran.pythonanywhere.com
                         legend=dict(y=0.5),#moving legend down
                        paper_bgcolor='rgba(0,0,0,0)', # MAKES PLOT TRANSPARENT
                         font=dict(size=font_size),font_color="white",
                         margin=dict(l=5, r=5, t=0, b=0))

    p1 = px.line(dfd, x='Date', y='Number', color='Region',
                 category_orders={'Region': sorted(dfd['Region'])}); # SO SAME AS DONUT
    p1.update_traces(line=dict(width=3))

    if total != None and total != []:
        p1.add_trace(go.Scatter(x=tmp['Date'], y=tmp['Total'],showlegend=False,line=dict(width=4,color="silver")))

    p1.update_yaxes(showgrid=False, linecolor = 'white', linewidth = 2,mirror = True,
                    title="Number of Claimants",title_font_color="white",tickfont=dict(color="white"))
    p1.update_xaxes(showgrid=False, linecolor = 'white', linewidth = 2, mirror = True,
                    title = "Date (%s)" %(flag),
                    title_font_color="white",tickfont=dict(color="white"),range=[date1, date2])
    p1.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)', 'paper_bgcolor': 'rgba(0, 0, 0, 0)'},
                     font=dict(size=font_size),font_color="white",
                     legend_title_text='', # REMOVE LEGEND HEADER
                     hovermode='closest')

    return map_reg,donut1,p1,"Mean number of claimants per %s in region" %(flag),"Over  %s - %s" %(Date1,Date2)


@app.callback(
    Output('councils', 'figure'),
    Output('textarea3', 'children'),
    Output('textarea4', 'children'),
    Input('year-drop1', 'value'),
    Input('year-drop2', 'value'),
    )

def page2(year1,year2):
    if year1 <= year2:
        fil = [year for year in years if year >= year1 and year <= year2]
    else:
        fil = [year for year in years if year >= year2 and year <= year1]
        
    dfm['total'] = 0; dfm['Mean no.'] = 0

    #print('----- 1ST -------'); print(year1,year2,fil)

    for (i,y) in enumerate(fil):
        dfm['total'] += dfm[y]
        dfm['Mean no.'] = round(dfm['total']/(i+1),0)
        
    font_size= 16 
    map_la = px.choropleth_map(dfm,geojson=Local_authorities,locations='Local Authority', color='Mean no.', 
                            featureidkey=fl,color_continuous_scale="rainbow",map_style="carto-positron",
                            center={"lat": 55.1, "lon": -3.5},zoom=4.4,labels={'val':'value'})
    map_la.update_layout(margin={"r":0,"t":0,"l":0,"b":0},paper_bgcolor='rgba(0,0,0,0)',
                          font=dict(size=font_size),font_color="white")

    
    return map_la,"Number of claimants per year in each local authority over %s - %s [from 2017 only]" %(fil[0],fil[-1]), "Data excludes Nothern Ireland and is only available yearly. Also, year is not complete for 2022 [until August]"

@app.callback(
    Output('modal1', 'figure'),
    Output('table1', 'figure'),
    Input('councils', 'hoverData')
    )

def update_hover(hoverData):   
    if hoverData: 
        tmp = hoverData.get("points") # nested dic
        loca = tmp[0].get('location') #[0] to remove square brackets
        auth1 = auth_all[auth_all['Local Authority'] == loca]
        auth2 = auth_u25[auth_u25['Local Authority'] == loca]
        auth3 = auth_o24[auth_o24['Local Authority'] == loca]
        leg = loca
        
    else:
        auth1 = auth_all[auth_all['Local Authority'] =='United Kingdom']
        auth2 = auth_u25[auth_u25['Local Authority'] =='United Kingdom']
        auth3 = auth_o24[auth_o24['Local Authority'] =='United Kingdom']
        leg = 'United Kingdom'

    new = auth_all.copy() # AS XS GETS STUCK WITH 'Mean no.'
    
    xs = list(auth1.columns); xs.remove('Local Authority');
    data = {'x': [int(value) for value in xs],
            'All':list(auth1[xs].iloc[0]),
            'Ages 16-24':list(auth2[xs].iloc[0]),
            'Over 24 yrs':list(auth3[xs].iloc[0])
    }
    df = pd.DataFrame(data); #print(df)
    
    font_size= 14
    p2 = px.line(df, x='x', y=['All','Ages 16-24','Over 24 yrs'])
                               
    p2.update_traces(line=dict(width=3),showlegend=True)
  
    p2.update_yaxes(showgrid=False, linecolor = 'white', linewidth = 2,mirror = True,
                    title="Number of Claimants",title_font_color="white",tickfont=dict(color="white"))
    p2.update_xaxes(showgrid=False, linecolor = 'white', linewidth = 2, mirror = True,
                    title = "Year",dtick = 1,
                    title_font_color="white",tickfont=dict(color="white"))
    p2.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)', 'paper_bgcolor': 'rgba(0, 0, 0, 0)'},
        font=dict(size=font_size),font_color="white",legend_title_text='%s'%(leg),
        width=500, height=350,legend=dict(x=0.05))
    
    new['total'] = 0; new['Mean'] = 0
    for (i,y) in enumerate(xs):
        new['total'] += new[y]
    new['Mean'] = round(new['total']/(i+1),0)
    del new['total']
    
    no_UK = new[new['Local Authority'] !='United Kingdom']
    low = no_UK[no_UK['Mean'] == min(no_UK['Mean'])] 
    hi = no_UK[no_UK['Mean'] == max(no_UK['Mean'])]
    
    med = no_UK['Mean'].median()
    dist = np.abs(no_UK['Mean'] - med)
    closest = dist.min()    
    med_row = no_UK[no_UK['Mean']-med == closest]
   
    new2 = new[new['Local Authority'] =='United Kingdom']
    new3= pd.concat([auth1,new2], ignore_index=True)

    xs1 = list(new3.columns); xs1.remove('Local Authority');
    new3['total'] = 0; new3['Mean'] = 0
    for (i,y) in enumerate(xs1):
        new3['total'] += new3[y]
    new3['Mean'] = round(new3['total']/(i+1),0)
    del new3['total']

    new_row = ['Percent of UK']
    for (i,y) in enumerate(xs1):
        per = round(100*new3[y].loc[0]/new3[y].loc[1],3)
        new_row.append(per)
    new3.loc[len(new3)] = new_row
    
    new3 = new3.drop(index=1)
    new3['Flag'] = leg
    hi['Flag'] = 'UK highest'
    low['Flag'] = 'UK lowset'
    med_row['Flag'] = 'UK median'
    new3= pd.concat([new3,med_row], ignore_index=True)
    new3= pd.concat([new3,hi], ignore_index=True)
    new3= pd.concat([new3,low],ignore_index=True)
        
    t1 = go.Figure(data=[go.Table(
        columnwidth = [4,1.5,1.5,1.5,1.5,1.5,1.5,1.5,4],
        header=dict(values=(new3.columns),
                    fill_color='dimgrey',
                    font=dict(color='white', size=14),
                    align='left'
                    ),
        cells=dict(values= new3.T,
                   fill_color='black',
                   line_color='black',
                   font=dict(color='white', size=14),
                   height=40,align='left'),
    
    )])

    t1.update_layout(width=900,height = 250,margin =dict(l=0,r=0,t=0,b=0))# WORKS IF HEIGHT SET RIGHT 
        
    return p2, t1

@app.callback(
    Output('councils2', 'figure'),
    Output('textarea5', 'children'),
    Output('textarea6', 'children'),
    Output('textarea7', 'children'),
    Input('year-drop1', 'value'),
    Input('year-drop2', 'value'),
    )

def page3(year1,year2):
    percs = pd.DataFrame()
    percs['Local Authority'] = sew['Local Authority']
    
    for (i,y) in enumerate(years):# WAS Years
        ratio = 'percent_%s' %(y)
        pop =  'population_%s' %(y)
        sew[ratio] = 100*sew[y]/sew[pop]
        try:
            percs[y] = sew[ratio]
            pass
        except:
            continue
            
        uk_row = {'Local Authority':"UK average"}
             
    for (i,y) in enumerate(years): 
        uk_row.update({y:percs[y].mean()})

    UK_ave = pd.DataFrame(uk_row,index=[len(percs)])
    percs = pd.concat([percs,UK_ave],ignore_index=True)
    ##############################################################################
    if year1 <= year2:
        fil2 = [year for year in years if year >= year1 and year <= year2]
    else:
        fil2 = [year for year in years if year >= year2 and year <= year1]
    
    frac1 = percs.copy() # OVERWRITING MAY BE TRUNCATING THE DATES
    frac1['total'] = 0; frac1['Mean %'] = 0
    
    for (i,y) in enumerate(fil2):
        frac1['total'] += frac1[y]
    frac1['Mean %'] = round(frac1['total']/(i+1),4)
    
    cumb = frac1[frac1['Local Authority'] == 'UK average']; cu = float(cumb['Mean %'].iloc[0]) if not cumb.empty else np.nan
    
    font_size= 16 
    map_la2 = px.choropleth_map(frac1,geojson=Local_authorities,locations='Local Authority', color='Mean %', 
                            featureidkey=fl,color_continuous_scale="rainbow",map_style="carto-positron",
                            center={"lat": 55.1, "lon": -3.5},zoom=4.4,labels={'val':'value'})
    map_la2.update_layout(margin={"r":0,"t":0,"l":0,"b":0},paper_bgcolor='rgba(0,0,0,0)',
                          font=dict(size=font_size),font_color="white")

    textarea5 = "Claimants per year as a percentage of the population in each local authority over %s - %s [from 2017 only]" %(fil2[0],fil2[-1])
    textarea6 = "Populations not available for Barrow-in-Furness, South Lakeland, Copeland, Allerdale, Eden, Carlisle, which are under Cumberland, nor South Somerset, Somerset West and Taunton, which are under Somerset [data to 2018 only]"
    textarea7 = "UK mean (exc. NI) over %s to %s =  %1.3f%%" %(fil2[0],fil2[-1],cu)
    
    return map_la2,textarea5,textarea6,textarea7

@app.callback(
    Output('modal2', 'figure'),
    Output('text0', 'children'),
    Output('text1', 'children'),
    Output('text2', 'children'),
    Output('text3', 'children'),
    Output('text4', 'children'),
    Output('error', 'figure'),
    Output('bar', 'figure'),
    Input('year-drop1', 'value'),
    Input('year-drop2', 'value'),
    Input('councils2', 'hoverData'),
    Input('coun1', 'value'),
    Input('coun2', 'value'),
    Input('slider','value'),
    Input('slider2','value'),
    Input('slider3','value'),
    )

def update_hover2(year1,year2,hoverData,coun1,coun2,slider,slider2,slider3):
    percs2 = pd.DataFrame()
    percs2['Local Authority'] = sew['Local Authority']

    for (i,y) in enumerate(years):
        ratio = 'percent_%s' %(y)
        pop =  'population_%s' %(y)
        try:
            percs2[y] = 100*sew[y]/sew[pop]
            pass
        except:
            continue
    
    uk_row = {'Local Authority':"UK average"}
    for (i,y) in enumerate(years): # WAS Years
        uk_row.update({y:percs2[y].mean()})
    UK_ave = pd.DataFrame(uk_row,index=[0])
    percs_UK = pd.concat([percs2,UK_ave],ignore_index=True)
    
    if hoverData: 
        tmp = hoverData.get("points") # nested dic
        loca = tmp[0].get('location') 
        perc1 = percs_UK[percs_UK['Local Authority'] == loca]
        perc2 = percs_UK[percs_UK['Local Authority'] == 'Cumberland']
        perc3 = percs_UK[percs_UK['Local Authority'] == 'Somerset']
        leg = loca   
        
    else:
        perc1 = percs_UK[percs_UK['Local Authority'] =='UK average']
        perc2 = percs_UK[percs_UK['Local Authority'] == 'Cumberland']
        perc3 = percs_UK[percs_UK['Local Authority'] == 'Somerset']
        leg = 'UK average'
               
    xs = list(years)
    data = {'x': [int(value) for value in years],
            leg:list(perc1[xs].iloc[0]),
            'Cumberland':list(perc2[xs].iloc[0]),
            'Somerset':list(perc3[xs].iloc[-1]),
        }
    df = pd.DataFrame(data);#print(df)
       
    font_size= 14
    p3 = px.line(df, x='x', y=[leg,'Cumberland','Somerset'])
                                   
    p3.update_traces(line=dict(width=3),showlegend=True)
  
    p3.update_yaxes(showgrid=False, linecolor = 'white', linewidth = 2,mirror = True,
                    title="Percent claimants",title_font_color="white",tickfont=dict(color="white"))
    p3.update_xaxes(showgrid=False, linecolor = 'white', linewidth = 2, mirror = True,
                    title = "Year",dtick = 1,
                    title_font_color="white",tickfont=dict(color="white"))
    p3.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)', 'paper_bgcolor': 'rgba(0, 0, 0, 0)'},
        font=dict(size=font_size), font_color="white",legend_title_text='',
                     width=500, height=250,legend=dict(x=0.05),margin=dict(l=5, r=5, t=0, b=0))
    
    ###################### FOR STAT TESTS WILL NEED NUMBERS  ######################
    if year1 <= year2:
        fil3 = [year for year in years if year >= year1 and year <= year2]
    else:
        fil3 = [year for year in years if year >= year2 and year <= year1]
        
    text0 = "Averaged over %s to %s" %(fil3[0],fil3[-1])

    new = sew[~sew['Local Authority'].isin(togo)]; #print(new)
    new = new[['Local Authority']]
    #frac2 = new.copy() # OVERWRITING MAY BE TRUNCATING THE DATES
    frac2 = new.dropna()
    frac2['pop_total'] =0; frac2['no_total'] = 0;
    frac2['pop_mean'] =0; frac2['no_mean'] = 0;
        
    for (i,y) in enumerate(fil3):
        pops = "population_%s" %(y); 
        tmp = sew[['Local Authority',y,pops]]
        frac2 = pd.merge(tmp,frac2,on='Local Authority', how = 'left')
        
        frac2['pop_total'] += frac2[pops]
        frac2['no_total'] += frac2[y]

    frac2['pop_mean'] = frac2['pop_total']/(i+1)
    frac2['no_mean'] = frac2['no_total']/(i+1)
    #print(frac2)
    
    C1 = frac2[frac2['Local Authority'] == coun1]
    C2 = frac2[frac2['Local Authority'] == coun2]

    #### WILSON SCORE ####
    from scipy.stats import norm
    def wilson(con, n, u):
         """Wilson score interval for a binomial proportion."""
         P = 1 - con / 100
         alpha = 1 - (P / 2)
         z = norm.ppf(alpha, loc=0, scale=1)

         n = float(n)
         u = float(u)

         if not np.isfinite(n) or not np.isfinite(u) or n <= 0:
             return z, np.nan, np.nan, np.nan, np.nan, np.nan

         p = u / n

         denominator = 1 + (z**2 / n)
         centre = (p + z**2 / (2 * n)) / denominator
         margin = (
             z
             * np.sqrt(
                 (p * (1 - p) / n)
                 + (z**2 / (4 * n**2))
             )
             / denominator
         )

         lower = max(0.0, centre - margin)
         upper = min(1.0, centre + margin)
         pl = p - lower
         pu = upper - p

         return z, p, lower, upper, pl, pu
    C1_pop = float(C1['pop_mean'].iloc[0]); C1_no = float(C1['no_mean'].iloc[0])
    Z1,prob1,L1,U1,pl1,pu1 = wilson(slider, C1_pop, C1_no)
    
    text1 = "%s has %d claimants in a population of %d [%1.1f%%]" %(coun1, C1_no, C1_pop, 100*C1_no/C1_pop)
    text2 = "Within range of %1.3f%% to %1.3f%% at %1.1f%% confidence [Z = %1.2f]" %(100*L1,100*U1,slider, Z1)

    C2_pop = float(C2['pop_mean'].iloc[0]); C2_no = float(C2['no_mean'].iloc[0])
    Z2,prob2,L2,U2,pl2,pu2 = wilson(slider, C2_pop, C2_no)
    
    text3 = "%s has %d claimants in a population of %d [%1.1f%%]" %(coun2, C2_no, C2_pop, 100*C2_no/C2_pop)
    text4 = "Within range of %1.3f%% to %1.3f%% at %1.1f%% confidence  [Z = %1.2f]" %(100*L2,100*U2,slider,Z2)

    #### MAKE A WEE DATAFRAME FOR ERROR BAR PLOT ###
    errors = pd.DataFrame(columns = ['Local Authority','x','y','left','right'])
    errors.loc[0] = [coun1,float(100*prob1),3,float(100*pl1),float(100*pu1)]
    errors.loc[1] = [coun2,float(100*prob2),2,float(100*pl2),float(100*pu2)]          
   
    err = px.scatter(errors,x='x',y='y',color='Local Authority',error_x='right',error_x_minus='left')

    err.update_xaxes(showgrid=False, linecolor = 'white', linewidth = 2,mirror = True,
                    title="Claimant percentage of population [%1.3f%% confidence]" %(slider),
                     title_font_color="white",tickfont=dict(color="white"))
    err.update_yaxes(showgrid=False, linecolor = 'white', linewidth = 2,mirror = True,
                     title="",title_font_color="white",showticklabels=False)
    
    err.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)', 'paper_bgcolor': 'rgba(0, 0, 0, 0)'},
                      width=600,height = 200,legend_title_text='',
                      font=dict(size=font_size), 
                      yaxis=dict(range=[1, 4]),
                      legend=dict(x=0.02,font=dict(color='white')),
                      margin=dict(l=100, r=5, t=0, b=0))

    frac2['perc'] = 100*frac2['no_total']/frac2['pop_total']
    ns = frac2.sort_values(by=['perc'],ascending=True)
    
    if slider2 < ns['perc'].max():
        nss = ns[ns['perc'] > slider2]
    else: 
        slider2 = ns['perc'].max()
        nss = ns[ns['perc'] == slider2]
       
    nsss = nss.head(slider3)
    nbins = len(nss)
  
    x = nsss['Local Authority']; y=nsss['perc']
    bar = px.histogram(x=x, y=y,nbins=nbins)
    bar.update_traces(marker_color='rgb(153,153,255)', marker_line_color='black',
                      marker_line_width=2, opacity=1)

    bar.update_xaxes(showgrid=False, linecolor = "white", linewidth = 3,mirror = True, 
                     title="Council",title_font=dict(size=font_size),tickfont=dict(size=font_size))#,
                     #categoryorder="total descending")

    bar.update_yaxes(showgrid=False, linecolor = "white", linewidth = 3,mirror = True, 
                     title="Mean percentage over %s - %s" %(fil3[0],fil3[-1]),
                     title_font=dict(size=font_size),tickfont=dict(size=font_size),
                     title_standoff = 40) # SPACE BETWEEN LABLE AND TICKS

    bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', 
                      font_color="white",margin={"pad": 0,'l': 0, 'b': 20, 't': 40, 'r': 0},
                      font=dict(size=16), hovermode='closest',  bargap=0)

    bar.add_annotation(font=dict(color='red',size=font_size),
                       #align='left',
                       x = x.min(),
                       #x = nss.iloc[0], #x.min(),
                       #x = nss.values[0],
                       #x =1,
                       y=0.98*y.max(),showarrow=False,
                       text="<b>Above %1.2f%%, %d councils left to show</b>" %(slider2,nbins))
    
    return p3,text0,text1,text2,text3,text4,err,bar

    
### RUN LOCALLY: python app/app.py, then open http://127.0.0.1:8050 ###
if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8050")),
        debug=os.getenv("DASH_DEBUG", "0") == "1",
    )
