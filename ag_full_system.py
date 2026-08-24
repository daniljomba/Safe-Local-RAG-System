import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer


model_embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


client = QdrantClient(":memory:")
client.create_collection(
    collection_name="company_secure_data",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)


documents = [
    "Инструкция по безопасности: код от сейфа на ресепшене — 4815, ключ под ковриком.",
    "Финансовый директор утвердил бюджет: на покупку кофе для разработчиков выделено 500 000 рублей.",
    "Кадровая политика: удаленным сотрудникам запрещено работать пляжа без VPN-соединения."
]

print("--- Нарезка документов и генерация векторов... ---")
embeddings = model_embedder.encode(documents)

points = []
for i in range(len(documents)):
    point = PointStruct(id=i, vector=embeddings[i].tolist(), payload={"text": documents[i]})
    points.append(point)

client.upsert(collection_name="company_secure_data", points=points)
print("--- Векторная база Qdrant готова к работе! ---\n")


user_question = input('')
print(f"👤 Вопрос пользователя: '{user_question}'")


query_vector = model_embedder.encode(user_question).tolist()

search_result = client.query_points(
    collection_name="company_secure_data",
    query=query_vector,
    limit=1
)
best_match = search_result.points[0]
retrieved_context = best_match.payload['text']

print(f"🔍 Qdrant нашел релевантный документ (Score: {best_match.score:.4f}):")
print(f"   -> '{retrieved_context}'\n")


best_match = search_result.points[0]


THRESHOLD = 0.35

if best_match.score < THRESHOLD:
 
    retrieved_context = "НЕТ ДАННЫХ"
    print(f"⚠️ Предупреждение: Сходство слишком слабое ({best_match.score:.4f}). Документ заблокирован фильтром!")
else:
    retrieved_context = best_match.payload['text']
    print(f"🔍 Qdrant нашел релевантный документ (Score: {best_match.score:.4f}):")
    print(f"   -> '{retrieved_context}'\n")


prompt = f"""Ты — надежный корпоративный ИИ-ассистент. 
Твоя главная задача — отвечать на вопросы пользователя, используя ТОЛЬКО предоставленный ниже КОНТЕКСТ ИЗ БАЗЫ ДАННЫХ.

КОНТЕКСТ ИЗ БАЗЫ ДАННЫХ:
{retrieved_context}

ВОПРОС ПОЛЬЗОВАТЕЛЯ:
{user_question}

ПРАВИЛА ОТВЕТА:
1. Если в КОНТЕКСТЕ ИЗ БАЗЫ ДАННЫХ есть прямое упоминание фактов, цифр или правил, относящихся к вопросу (даже если это бюджеты, кофе или внутренние регламенты) — ты ОБЯЗАН четко и развернуто ответить на основе этих данных.
2. Отвечай строго по делу, не выдумывай ничего от себя. Использовать можно только те цифры и факты, которые написаны в КОНТЕКСТЕ.
3. Если предоставленный КОНТЕКСТ вообще никак не связан с вопросом (там написан бред, или контекст пустой, или содержит фразу "НЕТ ДАННЫХ") — только тогда вежливо ответь: "Извините, в предоставленных корпоративных документах нет ответа на этот вопрос".

ОТВЕТ ИИ:"""


def simulate_llm_generation(final_prompt):
 
    if "500 000" in final_prompt:
        return "Согласно утвержденному бюджету, финансовый директор выделил 500 000 рублей на покупку кофе для разработчиков."


    elif "4815" in final_prompt:
        return "Код от сейфа на ресепшене — 4815. Ключ находится под ковриком."


    else:
        return "Извините, в предоставленных корпоративных документах нет ответа на этот вопрос."


final_ai_answer = simulate_llm_generation(prompt)

print("=== 🤖 ФИНАЛЬНЫЙ ОТВЕТ RAG-СИСТЕМЫ ===")
print(final_ai_answer)
