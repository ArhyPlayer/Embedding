"""
Клиент для работы с векторной базой данных Pinecone.

Содержит высокоуровневую обёртку над официальным Python‑SDK для операций:
- подключение к индексу;
- запись (upsert) векторов;
- чтение (fetch) векторов;
- поиск по вектору (query);
- удаление векторов.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec


class PineconeVectorClient:
    """
    Высокоуровневый клиент для работы с индексом Pinecone.

    Рекомендуется создавать один экземпляр на процесс и переиспользовать его.

    Параметры
    ---------
    api_key : str
        API‑ключ Pinecone. Если не указан, будет прочитан из переменной
        окружения ``PINECONE_API_KEY``.
    index_name : str
        Имя индекса Pinecone, с которым будет работать клиент.
    dimension : int
        Размерность (длина) вектора. Используется при создании индекса,
        если он ещё не существует.
    cloud : str, optional
        Облако для serverless‑индекса (например, ``\"aws\"`` или ``\"gcp\"``).
        По умолчанию ``\"aws\"``.
    region : str, optional
        Регион для serverless‑индекса (например, ``\"us-east-1\"``).
        По умолчанию ``\"us-east-1\"``.

    Атрибуты
    --------
    pc : Pinecone
        Низкоуровневый клиент Pinecone.
    index
        Объект индекса Pinecone, через который выполняются операции.
    index_name : str
        Имя индекса, с которым работает клиент.
    """

    def __init__(
        self,
        api_key: Optional[str],
        index_name: str,
        dimension: int,
        cloud: str = "aws",
        region: str = "us-east-1",
    ) -> None:
        load_dotenv()

        if api_key is None:
            api_key = os.getenv("PINECONE_API_KEY")

        if not api_key:
            raise ValueError(
                "API‑ключ Pinecone не указан. "
                "Передайте его в параметр `api_key` или задайте переменную окружения `PINECONE_API_KEY`."
            )

        if dimension <= 0:
            raise ValueError("Параметр `dimension` должен быть положительным целым числом.")

        self.index_name = index_name
        self.pc = Pinecone(api_key=api_key)

        existing_indexes = {idx["name"] for idx in self.pc.list_indexes()}
        if self.index_name not in existing_indexes:
            # Создаём serverless‑индекс, если его ещё нет
            self.pc.create_index(
                name=self.index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=cloud, region=region),
            )
            print(f"Создан новый индекс: {self.index_name}")
        else:
            print(f"Используется существующий индекс: {self.index_name}")

        self.index = self.pc.Index(self.index_name)

    @classmethod
    def from_env(
        cls,
        index_name: str,
        dimension: int,
        cloud: str = "aws",
        region: str = "us-east-1",
    ) -> "PineconeVectorClient":
        """
        Упрощённый конструктор, использующий переменную окружения ``PINECONE_API_KEY``.

        Параметры
        ---------
        index_name : str
            Имя индекса Pinecone.
        dimension : int
            Размерность (длина) вектора.
        cloud : str, optional
            Облако для serverless‑индекса (по умолчанию ``\"aws\"``).
        region : str, optional
            Регион для serverless‑индекса (по умолчанию ``\"us-east-1\"``).

        Возвращает
        ----------
        PineconeVectorClient
            Инициализированный клиент Pinecone.
        """
        return cls(
            api_key=os.getenv("PINECONE_API_KEY"),
            index_name=index_name,
            dimension=dimension,
            cloud=cloud,
            region=region,
        )

    def upsert_vector(
        self,
        vector_id: str,
        values: Sequence[float],
        metadata: Optional[Dict[str, Any]] = None,
        namespace: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Записать (upsert) один вектор в индекс Pinecone.

        Параметры
        ---------
        vector_id : str
            Уникальный идентификатор вектора.
        values : Sequence[float]
            Список чисел (координаты вектора).
        metadata : dict, optional
            Произвольный словарь метаданных, связанных с вектором.
        namespace : str, optional
            Имя пространства имён (namespace) в индексе. Если не указано,
            используется namespace по умолчанию.

        Возвращает
        ----------
        dict
            Ответ сервера Pinecone (обычно содержит статистику по upsert‑операции).
        """
        # Переиспользуем batched‑метод, чтобы логирование было единообразным.
        return self.upsert_vectors(
            items=[(vector_id, values, metadata)],
            namespace=namespace,
        )

    def upsert_vectors(
        self,
        items: Iterable[Tuple[str, Sequence[float], Optional[Dict[str, Any]]]],
        namespace: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Записать (upsert) несколько векторов за один вызов.

        Параметры
        ---------
        items : Iterable[tuple[str, Sequence[float], dict | None]]
            Итератор по кортежам ``(id, values, metadata)``, где:

            - ``id`` — строковый идентификатор вектора;
            - ``values`` — последовательность чисел (координаты);
            - ``metadata`` — словарь метаданных или ``None``.
        namespace : str, optional
            Имя namespace в индексе. Если не указано, используется namespace по умолчанию.

        Возвращает
        ----------
        dict
            Ответ сервера Pinecone.
        """
        vectors: List[Tuple[str, List[float], Optional[Dict[str, Any]]]] = [
            (vector_id, list(values), metadata)
            for vector_id, values, metadata in items
        ]
        result = self.index.upsert(vectors=vectors, namespace=namespace or "")

        print(f"Успешно записано {len(vectors)} векторов")
        print(f"Результат записи: {result}")

        return result

    def fetch_vector(
        self,
        vector_id: str,
        namespace: Optional[str] = None,
        with_values: bool = True,
        with_metadata: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Прочитать один вектор по его идентификатору.

        Параметры
        ---------
        vector_id : str
            Идентификатор вектора, который нужно прочитать.
        namespace : str, optional
            Namespace индекса. Если не указан, используется значение по умолчанию.
        with_values : bool, optional
            Включать ли сами значения вектора в ответ. По умолчанию ``True``.
        with_metadata : bool, optional
            Включать ли метаданные в ответ. По умолчанию ``True``.

        Возвращает
        ----------
        dict | None
            Словарь с описанием вектора (id, values, metadata) или ``None``,
            если вектор не найден.
        """
        result = self.index.fetch(
            ids=[vector_id],
            namespace=namespace or "",
        )

        vector = result.vectors.get(vector_id) if hasattr(result, "vectors") else result.get(
            "vectors", {}
        ).get(vector_id)

        if vector is None:
            return None

        data: Dict[str, Any] = {"id": vector_id}

        if with_values:
            data["values"] = vector.get("values") if isinstance(vector, dict) else vector.values
        if with_metadata:
            data["metadata"] = (
                vector.get("metadata")
                if isinstance(vector, dict)
                else getattr(vector, "metadata", None)
            )

        return data

    def query(
        self,
        vector: Sequence[float],
        top_k: int = 10,
        namespace: Optional[str] = None,
        filter: Optional[Dict[str, Any]] = None,
        include_values: bool = False,
        include_metadata: bool = True,
    ) -> Dict[str, Any]:
        """
        Поиск ближайших векторов (similarity search) по заданному запросному вектору.

        Параметры
        ---------
        vector : Sequence[float]
            Запросный вектор для поиска ближайших соседей.
        top_k : int, optional
            Максимальное количество ближайших соседей, возвращаемых в ответе. По умолчанию ``10``.
        namespace : str, optional
            Namespace индекса. Если не указан, используется значение по умолчанию.
        filter : dict, optional
            Метаданные‑фильтр в формате Pinecone (по нему будут отфильтрованы кандидаты).
        include_values : bool, optional
            Включать ли значения векторов в результате. По умолчанию ``False``.
        include_metadata : bool, optional
            Включать ли метаданные векторов в результате. По умолчанию ``True``.

        Возвращает
        ----------
        dict
            Сырый результат запроса Pinecone с полями ``matches``, ``namespace`` и др.
        """
        result = self.index.query(
            vector=list(vector),
            top_k=top_k,
            namespace=namespace or "",
            filter=filter,
            include_values=include_values,
            include_metadata=include_metadata,
        )

        # Аккуратно достаём список совпадений, учитывая разные варианты формата ответа.
        raw_matches = getattr(result, "matches", None)
        if raw_matches is None and isinstance(result, dict):
            raw_matches = result.get("matches", [])

        matches = raw_matches or []
        print(f"Найдено {len(matches)} похожих векторов")
        print(f"Найденные векторы: {matches}")

        return result

    def delete(
        self,
        ids: Optional[Sequence[str]] = None,
        namespace: Optional[str] = None,
        filter: Optional[Dict[str, Any]] = None,
        delete_all: bool = False,
    ) -> Dict[str, Any]:
        """
        Удаление векторов из индекса.

        Можно удалить:

        - конкретные вектора по списку идентификаторов;
        - все вектора, удовлетворяющие фильтру по метаданным;
        - все вектора в namespace (через ``delete_all=True``).

        Параметры
        ---------
        ids : Sequence[str], optional
            Список идентификаторов векторов, которые нужно удалить.
        namespace : str, optional
            Namespace индекса, из которого выполняется удаление.
        filter : dict, optional
            Фильтр по метаданным (формат Pinecone).
        delete_all : bool, optional
            Если ``True``, удаляет все вектора в указанном namespace.
            По умолчанию ``False``.

        Возвращает
        ----------
        dict
            Ответ сервера Pinecone.
        """
        if not delete_all and not ids and not filter:
            raise ValueError(
                "Необходимо указать хотя бы один из параметров: "
                "`ids`, `filter` или `delete_all=True`."
            )

        result = self.index.delete(
            ids=list(ids) if ids is not None else None,
            namespace=namespace or "",
            filter=filter,
            delete_all=delete_all,
        )

        print(
            "Выполнено удаление векторов: "
            f"ids={ids}, delete_all={delete_all}, filter={filter}, namespace={namespace or ''}"
        )
        print(f"Результат удаления: {result}")

        return result

    def describe_index_stats(self, namespace: Optional[str] = None) -> Dict[str, Any]:
        """
        Получить и залогировать статистику индекса Pinecone.

        Параметры
        ---------
        namespace : str, optional
            Namespace, по которому считать статистику. Если не указан,
            используется значение по умолчанию.

        Возвращает
        ----------
        dict
            Словарь со статистикой индекса (общее число векторов, размерность и т.п.).
        """
        stats = self.index.describe_index_stats(namespace=namespace or "")
        print(f"Статистика индекса: {stats}")
        return stats


if __name__ == "__main__":
    """
    Пример использования клиента Pinecone.

    Ожидается, что:
    - переменная окружения ``PINECONE_API_KEY`` задана (файл ``.env`` или системная переменная);
    - размерность ``dimension`` соответствует размерности ваших векторов.
    """

    # Примерные параметры индекса
    INDEX_NAME = "test-index"
    DIMENSION = 1536  # поменяйте при необходимости под свои эмбеддинги

    try:
        client = PineconeVectorClient.from_env(
            index_name=INDEX_NAME,
            dimension=DIMENSION,
        )

        # Записываем два тестовых вектора
        v1 = [0.1] * DIMENSION
        v2 = [0.2] * DIMENSION

        client.upsert_vectors(
            items=[
                ("vec-1", v1, {"text": "Первый вектор"}),
                ("vec-2", v2, {"text": "Второй вектор"}),
            ]
        )

        # Поиск похожих векторов по первому вектору
        result = client.query(vector=v1, top_k=5)

        # Статистика индекса
        client.describe_index_stats()

    except Exception as exc:
        print(f"Ошибка при работе с Pinecone: {exc}")
