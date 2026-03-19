from fastapi import FastAPI, Request, Query
from fastapi.responses import JSONResponse
try:
    from .chatbot_engine import chat1
except ImportError:
    from chatbot_engine import chat1
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI()
#Enable CORS
origins = [
    "http://127.0.0.1:5500",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allow all headers
)
firstTime = True
level = "NI"
@app.get("/")
async def root(request: Request, message: str = Query(..., alias="message")):
    global level
    try: 
        print("Mensaje::: "+message)
        level, response = chat1(message,level)
    except Exception as e:
        response = str(e)
    return JSONResponse(content={"message": response})
