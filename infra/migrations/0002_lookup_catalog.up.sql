-- Danh mục tra cứu theo phiên bản nội dung. Phiên bản cũ được giữ để lui về.
CREATE TABLE lookup_catalogs (
    catalog_version text PRIMARY KEY,
    inventory_sha256 text NOT NULL CHECK (inventory_sha256 ~ '^[0-9a-f]{64}$'),
    is_current boolean NOT NULL DEFAULT false,
    seeded_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX lookup_catalogs_one_current ON lookup_catalogs (is_current) WHERE is_current;

CREATE TABLE lookup_labels (
    catalog_version text NOT NULL REFERENCES lookup_catalogs ON DELETE CASCADE,
    label_id integer NOT NULL CHECK (label_id >= 0),
    source_label text NOT NULL,
    PRIMARY KEY (catalog_version, label_id),
    UNIQUE (catalog_version, source_label)
);

CREATE TABLE lookup_entries (
    catalog_version text NOT NULL,
    entry_id text NOT NULL,
    label_id integer NOT NULL,
    file_name text NOT NULL CHECK (file_name ~ '^[A-Za-z0-9_-]+\.(mp4|webm)$'),
    size_bytes bigint NOT NULL CHECK (size_bytes > 0),
    sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    decode_ok boolean NOT NULL,
    variant_code text CHECK (variant_code IN ('B', 'N', 'T')),
    region text, -- chỉ ghi khi metadata nguồn có căn cứ; VieSign hiện không có
    attribution text NOT NULL,
    rights_status text NOT NULL,
    PRIMARY KEY (catalog_version, entry_id),
    FOREIGN KEY (catalog_version, label_id) REFERENCES lookup_labels ON DELETE CASCADE
);
CREATE INDEX lookup_entries_label ON lookup_entries (catalog_version, label_id);

-- model_key = repo@revision. Khoảng một nghìn nhãn nên quét tuần tự, không cần index ANN.
CREATE TABLE lookup_embeddings (
    catalog_version text NOT NULL,
    label_id integer NOT NULL,
    model_key text NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (catalog_version, model_key, label_id),
    FOREIGN KEY (catalog_version, label_id) REFERENCES lookup_labels ON DELETE CASCADE
);
