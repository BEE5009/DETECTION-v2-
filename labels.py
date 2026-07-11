THAI_LABELS = [
    'ก', 'ข', 'ค', 'ฆ', 'ง', 'จ', 'ฉ', 'ช', 'ซ', 'ฌ', 'ญ', 'ฎ', 'ฏ', 'ฐ', 'ฑ', 'ฒ', 'ณ', 'ด', 'ต', 'ถ', 'ท', 'ธ', 'น', 'บ', 'ป', 'ผ', 'ฝ', 'พ', 'ฟ', 'ภ', 'ม', 'ย', 'ร', 'ล', 'ว', 'ศ', 'ษ', 'ส', 'ห', 'ฬ', 'อ', 'ฮ', 'เอก', 'โท', 'ตรี', 'จัตวา', 'สระอะ', 'สระอา', 'สระอำ', 'สระอุ', 'สระอู', 'สระแอ', 'สระเอ', '◌ั', '◌็', 'ฯ', 'ฤ', '◌์', 'ๆ'
]


def get_label_reference():
    return {index: label for index, label in enumerate(THAI_LABELS)}


def describe_label(value):
    label = resolve_label_name(value)
    if isinstance(value, str):
        try:
            index = int(value)
        except ValueError:
            return str(label)
        if 0 <= index < len(THAI_LABELS):
            return f'{index}: {THAI_LABELS[index]}'
        return str(label)

    if isinstance(value, (int, float)):
        index = int(value)
        if 0 <= index < len(THAI_LABELS):
            return f'{index}: {THAI_LABELS[index]}'

    return str(label)


def resolve_label_name(value):
    if isinstance(value, str):
        if value in THAI_LABELS:
            return value
        try:
            index = int(value)
        except ValueError:
            return value
        if 0 <= index < len(THAI_LABELS):
            return THAI_LABELS[index]
        if 1 <= index <= len(THAI_LABELS):
            return THAI_LABELS[index - 1]
        return value

    if isinstance(value, (int, float)):
        index = int(value)
        if 0 <= index < len(THAI_LABELS):
            return THAI_LABELS[index]
        if 1 <= index <= len(THAI_LABELS):
            return THAI_LABELS[index - 1]

    return str(value)


def normalize_labels(labels):
    return [resolve_label_name(label) for label in labels]
