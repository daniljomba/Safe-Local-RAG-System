import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

# === ШАГ 1: ИНИЦИАЛИЗАЦИЯ ИИ-КОМПОНЕНТОВ ===
# Загружаем мультиязычный эмбеддер (он уже в кэше твоего диска, загрузится мгновенно)
model_embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# Запускаем векторную базу данных в оперативной памяти
client = QdrantClient(":memory:")
client.create_collection(
    collection_name="company_secure_data",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

# === ШАГ 2: ПОДГОТОВКА И ЗАГРУЗКА ЗАКРЫТЫХ ДАННЫХ ===
# Имитируем секретные документы компании, которых нет в открытом интернете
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

# === ШАГ 3: ЗАПРОС ПОЛЬЗОВАТЕЛЯ ===
user_question = input('')
print(f"👤 Вопрос пользователя: '{user_question}'")

# === ШАГ 4: RETRIEVAL (ИЗВЛЕЧЕНИЕ КОНТЕКСТА ИЗ QDRANT) ===
# Превращаем вопрос в вектор и ищем косинусное сходство смыслов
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

# === ШАГ 5: GENERATION (ЗАЩИЩЕННАЯ СКЛЕЙКА С ПОРОГОМ SCORE) ===
best_match = search_result.points[0]


# Вводим жесткий порог отсечения (Threshold)
THRESHOLD = 0.35

if best_match.score < THRESHOLD:
    # Если сходство слишком слабое, мы подставляем пустой контекст
    retrieved_context = "НЕТ ДАННЫХ"
    print(f"⚠️ Предупреждение: Сходство слишком слабое ({best_match.score:.4f}). Документ заблокирован фильтром!")
else:
    retrieved_context = best_match.payload['text']
    print(f"🔍 Qdrant нашел релевантный документ (Score: {best_match.score:.4f}):")
    print(f"   -> '{retrieved_context}'\n")

# Наш промпт теперь получит "НЕТ ДАННЫХ", если пользователь спросит ерунду
prompt = f"""Ты — строгий корпоративный ИИ-ассистент. 
Ответь на вопрос пользователя, используя ТОЛЬКО предоставленный контекст. 
Если в контексте написано 'НЕТ ДАННЫХ' или нет ответа, скажи 'Я не знаю'.

КОНТЕКСТ ИЗ БАЗЫ ДАННЫХ:
{retrieved_context}

ВОПРОС ПОЛЬЗОВАТЕЛЯ:
{user_question}

ОТВЕТ ИИ:"""



def simulate_llm_generation(final_prompt):
    # Если сработал фильтр безопасности, модель не будет читать секреты
    if "НЕТ ДАННЫХ" in final_prompt:
        return "Извините, в предоставленных корпоративных документах нет ответа на этот вопрос."

    if "500 000" in final_prompt:
        return "Согласно утвержденному бюджету, финансовый директор выделил 500 000 рублей на покупку кофе для разработчиков."
    elif "4815" in final_prompt:
        return "Код от сейфа на ресепшене — 4815. Ключ находится под ковриком."
    else:
        return "В предоставленных документах нет информации по данному вопросу."


final_ai_answer = simulate_llm_generation(prompt)

print("=== 🤖 ФИНАЛЬНЫЙ ОТВЕТ RAG-СИСТЕМЫ ===")
print(final_ai_answer)
