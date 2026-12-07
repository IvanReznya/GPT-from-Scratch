from tokenizer.bpe import BPETokenizer

train_text = (
    "Модель учится предсказывать следующий токен. "
    "Языковая модель обрабатывает текст как последовательность токенов. "
    "Токенизатор разбивает новый текст на части."
)

test_text = "Языковая модель предсказывает следующий токен."
byte_count = len(test_text.encode("utf-8"))

for target_size in (256, 272, 288):
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, vocab_size=target_size)

    token_ids = tokenizer.encode(test_text)
    assert tokenizer.decode(token_ids) == test_text

    print(
        f"Словарь: {len(tokenizer.vocab):3d} | "
        f"Токенов: {len(token_ids):3d} | "
        f"Байт на токен: {byte_count / len(token_ids):.2f}"
    )
