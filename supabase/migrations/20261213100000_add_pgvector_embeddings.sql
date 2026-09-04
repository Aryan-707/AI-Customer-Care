create extension if not exists vector;

alter table knowledge_base
  add column if not exists embedding vector(768);

create index if not exists knowledge_base_embedding_idx
  on knowledge_base
  using hnsw (embedding vector_cosine_ops);
