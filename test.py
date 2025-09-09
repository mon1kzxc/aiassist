from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from llama_cpp import Llama
import os
import pandas as pd

app = FastAPI()

model_path = "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf"
csv_file_path = "/home/monik/model/all_files_result.csv"

try:
    llm = Llama(model_path=model_path, n_gpu_layers=0)
except Exception as e:
    raise RuntimeError(f"Ошибка загрузки модели: {e}")

system_prompt = (
    "Отвечай на вопросы, используя предоставленный контекст. "
    "Если информации нет — отвечай по своему знанию."
)

MAX_CONTEXT_LENGTH = 450  


class PromptRequest(BaseModel):
    prompt: str
    max_tokens: int = 300
    temperature: float = 0.7
    top_p: float = 0.95
    repeat_penalty: float = 1.1


def tokenize(text):
    return llm.tokenize(text.encode("utf-8"))


def truncate_text(text, max_tokens):
    tokens = tokenize(text)
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
        return llm.detokenize(tokens).decode("utf-8", errors="ignore")
    return text

def load_data(csv_path, max_rows=1000):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Файл '{csv_path}' не найден.")
    df = pd.read_csv(csv_path, on_bad_lines='skip').head(max_rows)
    required_columns = ["text", "entities", "key_phrases", "topics"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Не хватает столбцов в CSV: {missing}")
    chunks = []
    for _, row in df.iterrows():
        text = str(row["text"]).replace("?", "").strip()
        entities = str(row["entities"]).strip()
        key_phrases = str(row["key_phrases"]).strip()
        topics = str(row["topics"]).strip()
        chunk = f"Текст: {text}\nСущности: {entities}\nКлючевые фразы: {key_phrases}\nТемы: {topics}"
        chunks.append(chunk)
    return chunks


try:
    context_chunks = load_data(csv_file_path)
    if not context_chunks:
        raise ValueError("Нет данных для обработки.")
except Exception as e:
    raise RuntimeError(f"Ошибка подготовки данных: {e}")


@app.post("/search")
async def generate(request: PromptRequest):
    try:
        relevant_context = context_chunks[0]

        truncated_context = truncate_text(relevant_context, MAX_CONTEXT_LENGTH)

        full_prompt = (
            f"{system_prompt}\n\nКонтекст:\n{truncated_context}\n\nВопрос: {request.prompt}"
        )

        output = llm(
            prompt=full_prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            repeat_penalty=request.repeat_penalty,
            stop=["\n\n"],
            echo=False
        )

        response_text = output["choices"][0]["text"].strip()
        return {"response": response_text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации ответа: {str(e)}")
