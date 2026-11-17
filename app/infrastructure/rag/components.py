# -*- coding: utf-8 -*-
"""品类知识库 RAG 与向量检索原语。

基于 OpenAI 兼容 Embedding 接口与 Qdrant AsyncQdrantClient 构建统一的文档解析、
近似 Token 切块、向量索引与过滤检索组件：
- 文档模型：DocumentChunk / DocumentInfo / KnowledgeHit
- 文本切片：TextParser / ApproxTokenChunker
- 向量编码：EmbeddingResponse / EmbeddingModelBase / OpenAIEmbeddingModel
- 知识存储：QdrantStore / KnowledgeBase
"""
from __future__ import annotations

import copy
import uuid
from pathlib import Path
from typing import Any

import openai
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient, models

from app.infrastructure.agent_types import OpenAICredential, TextBlock


class DocumentChunk(BaseModel):
    """知识库单个文本片段及其随附元数据。"""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    content: TextBlock | str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentInfo(BaseModel):
    """知识库已入库文档的摘要与元数据。"""

    model_config = ConfigDict(extra="allow")

    document_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeHit(BaseModel):
    """向量检索命中的单条知识片段与相似度分值。"""

    model_config = ConfigDict(extra="allow")

    document_id: str
    score: float
    chunk: DocumentChunk


def _chunk_to_text(content: TextBlock | str | Any) -> str:
    if isinstance(content, TextBlock):
        return content.text
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    return str(getattr(content, "text", content))


class TextParser:
    """读取纯文本或 Markdown 文件为原始片段列表。"""

    async def parse(self, file_path: str, filename: str | None = None) -> list[DocumentChunk]:
        path = Path(file_path)
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return []
        source_name = filename or path.name
        return [
            DocumentChunk(
                content=TextBlock(text=text),
                metadata={"source": source_name, "filename": source_name},
            ),
        ]


class ApproxTokenChunker:
    """按近似 Token 上限与重叠窗口对文档进行平滑切块。"""

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须为正整数")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap 必须处于 [0, chunk_size) 区间")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _split_text(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []
        pieces: list[str] = []
        start = 0
        total = len(text)
        min_window = max(1, self.chunk_size // 2)
        while start < total:
            raw_end = min(total, start + self.chunk_size)
            end = raw_end
            if raw_end < total:
                # 尽量沿段落/句末切分，减少截断完整语句
                window = text[start + min_window : raw_end]
                for sep in ("\n\n", "\n", "。", "！", "？", "；", ". ", " "):
                    pos = window.rfind(sep)
                    if pos != -1:
                        end = start + min_window + pos + len(sep)
                        break
            segment = text[start:end].strip()
            if segment:
                pieces.append(segment)
            if end >= total:
                break
            next_start = max(start + 1, end - self.overlap)
            start = next_start
        return pieces

    async def chunk(self, sections: list[DocumentChunk]) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for section in sections:
            text = _chunk_to_text(section.content)
            for idx, piece in enumerate(self._split_text(text)):
                meta = copy.deepcopy(section.metadata)
                meta["chunk_index"] = len(chunks)
                meta["section_chunk_index"] = idx
                chunks.append(DocumentChunk(content=TextBlock(text=piece), metadata=meta))
        return chunks


class EmbeddingResponse(BaseModel):
    """统一向量编码输出结构。"""

    model_config = ConfigDict(extra="allow")

    embeddings: list[list[float]] = Field(default_factory=list)


class EmbeddingModelBase:
    """向量模型统一抽象基类。"""

    def __init__(
        self,
        credential: OpenAICredential | None = None,
        model: str = "",
        dimensions: int = 1536,
        parameters: dict[str, Any] | None = None,
        context_size: int = 8192,
        batch_size: int = 16,
        max_retries: int = 0,
        retry_delay: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self.credential = credential or OpenAICredential()
        self.model = model
        self.dimensions = int(dimensions)
        self.parameters = dict(parameters or {})
        self.context_size = int(context_size)
        self.batch_size = max(1, int(batch_size))
        self.max_retries = int(max_retries)
        self.retry_delay = float(retry_delay)
        self.extra_kwargs = kwargs

    async def __call__(self, inputs: list[str] | str, **kwargs: Any) -> EmbeddingResponse:
        raise NotImplementedError


class OpenAIEmbeddingModel(EmbeddingModelBase):
    """OpenAI 兼容 `/v1/embeddings` 异步向量编码实现。"""

    def __init__(
        self,
        credential: OpenAICredential | None = None,
        model: str = "",
        dimensions: int = 1536,
        *,
        pass_dimensions: bool = True,
        parameters: dict[str, Any] | None = None,
        context_size: int = 8192,
        batch_size: int = 16,
        max_retries: int = 0,
        retry_delay: float = 0.0,
        client_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            credential=credential,
            model=model,
            dimensions=dimensions,
            parameters=parameters,
            context_size=context_size,
            batch_size=batch_size,
            max_retries=max_retries,
            retry_delay=retry_delay,
            **kwargs,
        )
        self.pass_dimensions = pass_dimensions
        opts = dict(client_kwargs or {})
        opts.setdefault("max_retries", self.max_retries)
        base_url = (self.credential.base_url or "").strip() or None
        self.client = openai.AsyncOpenAI(
            api_key=self.credential.api_key or "sk-empty",
            base_url=base_url,
            **opts,
        )

    async def __call__(self, inputs: list[str] | str, **kwargs: Any) -> EmbeddingResponse:
        texts = [inputs] if isinstance(inputs, str) else [str(item) for item in inputs]
        if not texts:
            return EmbeddingResponse(embeddings=[])
        all_embeddings: list[list[float]] = []
        for offset in range(0, len(texts), self.batch_size):
            batch = texts[offset : offset + self.batch_size]
            req: dict[str, Any] = {
                "model": self.model,
                "input": batch,
                **self.parameters,
                **kwargs,
            }
            if self.pass_dimensions:
                req["dimensions"] = self.dimensions
            resp = await self.client.embeddings.create(**req)
            sorted_data = sorted(resp.data, key=lambda item: getattr(item, "index", 0))
            all_embeddings.extend(list(item.embedding) for item in sorted_data)
        return EmbeddingResponse(embeddings=all_embeddings)


class QdrantStore:
    """基于 Qdrant AsyncQdrantClient 的持久化/内存向量库封装。"""

    def __init__(
        self,
        url: str | None = None,
        path: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.url = url
        self.path = path
        if url:
            self.client = AsyncQdrantClient(url=url, api_key=api_key, **kwargs)
        elif path:
            Path(path).mkdir(parents=True, exist_ok=True)
            self.client = AsyncQdrantClient(path=str(path), **kwargs)
        else:
            self.client = AsyncQdrantClient(location=":memory:", **kwargs)

    async def ensure_collection(self, collection: str, dimensions: int) -> None:
        if await self.client.collection_exists(collection):
            return
        await self.client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE),
        )

    async def collection_exists(self, collection: str) -> bool:
        return bool(await self.client.collection_exists(collection))

    async def list_documents(self, collection: str) -> list[DocumentInfo]:
        if not await self.collection_exists(collection):
            return []
        docs: dict[str, dict[str, Any]] = {}
        offset: Any = None
        while True:
            points, next_offset = await self.client.scroll(
                collection_name=collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                doc_id = str(payload.get("document_id") or "")
                if not doc_id or doc_id in docs:
                    continue
                doc_meta = payload.get("document_metadata") or payload.get("metadata") or {}
                docs[doc_id] = copy.deepcopy(dict(doc_meta))
            if next_offset is None:
                break
            offset = next_offset
        return [DocumentInfo(document_id=doc_id, metadata=meta) for doc_id, meta in docs.items()]

    async def delete_document(self, collection: str, document_id: str) -> None:
        if not await self.collection_exists(collection):
            return
        await self.client.delete(
            collection_name=collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        ),
                    ],
                ),
            ),
        )

    async def upsert_chunks(
        self,
        collection: str,
        document_id: str,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
        document_metadata: dict[str, Any] | None = None,
    ) -> None:
        if not chunks:
            return
        points: list[models.PointStruct] = []
        base_doc_meta = copy.deepcopy(dict(document_metadata or {}))
        for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
            merged_meta = {**base_doc_meta, **copy.deepcopy(dict(chunk.metadata or {}))}
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection}:{document_id}:{idx}"))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=list(vector),
                    payload={
                        "document_id": document_id,
                        "chunk_index": idx,
                        "text": _chunk_to_text(chunk.content),
                        "metadata": merged_meta,
                        "document_metadata": base_doc_meta or merged_meta,
                    },
                ),
            )
        await self.client.upsert(collection_name=collection, points=points)

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[KnowledgeHit]:
        if not await self.collection_exists(collection):
            return []
        qdrant_filter = None
        if metadata_filter:
            conditions = [
                models.FieldCondition(
                    key=f"metadata.{key}",
                    match=models.MatchValue(value=value),
                )
                for key, value in metadata_filter.items()
            ]
            qdrant_filter = models.Filter(must=conditions)
        response = await self.client.query_points(
            collection_name=collection,
            query=list(query_vector),
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        )
        hits: list[KnowledgeHit] = []
        for point in getattr(response, "points", []) or []:
            payload = point.payload or {}
            hits.append(
                KnowledgeHit(
                    document_id=str(payload.get("document_id") or ""),
                    score=float(getattr(point, "score", 0.0) or 0.0),
                    chunk=DocumentChunk(
                        content=TextBlock(text=str(payload.get("text") or "")),
                        metadata=dict(payload.get("metadata") or {}),
                    ),
                ),
            )
        return hits

    async def close(self) -> None:
        close_fn = getattr(self.client, "close", None)
        if close_fn is not None:
            result = close_fn()
            if hasattr(result, "__await__"):
                await result


class KnowledgeBase:
    """组合向量模型与 QdrantStore 的统一品类知识库接口。"""

    def __init__(
        self,
        name: str,
        description: str,
        embedding_model: EmbeddingModelBase,
        vector_store: QdrantStore,
        collection: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.collection = collection
        self.metadata_filter = dict(metadata_filter) if metadata_filter else None

    async def ensure_collection(self) -> None:
        await self.vector_store.ensure_collection(self.collection, self.embedding_model.dimensions)

    async def list_documents(self) -> list[DocumentInfo]:
        return await self.vector_store.list_documents(self.collection)

    async def delete_document(self, document_id: str) -> None:
        await self.vector_store.delete_document(self.collection, document_id)

    async def insert_document(
        self,
        chunks: list[DocumentChunk],
        document_id: str,
        document_metadata: dict[str, Any] | None = None,
    ) -> None:
        if not chunks:
            return
        await self.ensure_collection()
        texts = [_chunk_to_text(chunk.content) for chunk in chunks]
        emb_resp = await self.embedding_model(texts)
        vectors = emb_resp.embeddings
        if len(vectors) != len(chunks):
            raise ValueError(f"向量数量 {len(vectors)} 与文本片段数量 {len(chunks)} 不一致")
        await self.vector_store.upsert_chunks(
            self.collection,
            document_id,
            chunks,
            vectors,
            document_metadata=document_metadata,
        )

    async def search(
        self,
        queries: list[str] | str,
        top_k: int = 5,
    ) -> list[KnowledgeHit]:
        query_list = [queries] if isinstance(queries, str) else [str(q) for q in queries]
        if not query_list:
            return []
        emb_resp = await self.embedding_model(query_list)
        all_hits: list[KnowledgeHit] = []
        for vector in emb_resp.embeddings:
            hits = await self.vector_store.search(
                self.collection,
                vector,
                top_k=top_k,
                metadata_filter=self.metadata_filter,
            )
            all_hits.extend(hits)
        if len(query_list) > 1:
            all_hits.sort(key=lambda item: item.score, reverse=True)
        return all_hits[:top_k]
