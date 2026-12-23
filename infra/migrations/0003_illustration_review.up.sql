-- Hồ sơ duyệt ảnh minh hoạ (nội bộ). API không đọc các bảng này, chỉ đọc snapshot đã ghim.
CREATE TABLE illustration_sets (
    set_pk bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    entry_id text NOT NULL,
    source_sha256 text NOT NULL CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
    set_version text NOT NULL,
    step_count integer NOT NULL CHECK (step_count BETWEEN 1 AND 20),
    created_at timestamptz NOT NULL DEFAULT now(),
    -- Phê duyệt cả bộ: digest gồm hash ảnh + mô tả theo thứ tự bước tại lúc duyệt.
    approved_digest text CHECK (approved_digest ~ '^[0-9a-f]{64}$'),
    approved_by text,
    approved_at timestamptz,
    revoked_at timestamptz,
    revoked_by text,
    revoke_reason text,
    UNIQUE (entry_id, set_version),
    CHECK (num_nulls(approved_digest, approved_by, approved_at) IN (0, 3)),
    CHECK (num_nulls(revoked_at, revoked_by, revoke_reason) IN (0, 3))
);

-- Sinh lại là thêm dòng attempt mới ở trạng thái chờ duyệt; dòng cũ giữ nguyên để đối chiếu.
CREATE TABLE illustration_images (
    image_pk bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    set_pk bigint NOT NULL REFERENCES illustration_sets ON DELETE RESTRICT,
    step_index integer NOT NULL CHECK (step_index >= 1),
    attempt integer NOT NULL CHECK (attempt >= 1),
    image_sha256 text NOT NULL CHECK (image_sha256 ~ '^[0-9a-f]{64}$'),
    staging_name text NOT NULL,
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'wrong', 'regenerate')),
    description_vi text NOT NULL DEFAULT '',
    reviewer text,
    reviewed_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (set_pk, step_index, attempt),
    CHECK ((status = 'pending') = (reviewer IS NULL AND reviewed_at IS NULL)),
    CHECK (status <> 'approved' OR btrim(description_vi) <> '')
);

CREATE TABLE illustration_reviews (
    review_pk bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    image_pk bigint NOT NULL REFERENCES illustration_images ON DELETE RESTRICT,
    status text NOT NULL,
    description_vi text NOT NULL,
    reviewer text NOT NULL,
    reviewed_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE illustration_snapshots (
    snapshot_version text PRIMARY KEY,
    snapshot_sha256 text NOT NULL CHECK (snapshot_sha256 ~ '^[0-9a-f]{64}$'),
    created_by text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE illustration_snapshot_sets (
    snapshot_version text NOT NULL REFERENCES illustration_snapshots ON DELETE RESTRICT,
    set_pk bigint NOT NULL REFERENCES illustration_sets ON DELETE RESTRICT,
    PRIMARY KEY (snapshot_version, set_pk)
);
