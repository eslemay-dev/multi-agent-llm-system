# import numpy as np
# import matplotlib.pyplot as plt

# # • “Bir devlet hastanesinin acil servisine saatte ortalama 150 hasta gelmektedir.
# # Belirli bir saat diliminde 170 hasta gelme olasılığı Poisson dağılımı ile hesaplanacaktır.”

# lam = 150
# data = np.random.poisson(lam, 100000)

# oran = sum(data == 170) / len(data)

# print("Yaklaşık olasılık:", oran)
# plt.hist(data, bins=30)
# plt.title("Saatlik Hasta Sayısı Dağılımı")
# plt.xlabel("Hasta Sayısı")
# plt.ylabel("Frekans")
# plt.show()



import os
import re
from groq import Groq

# ─────────────────────────────────────────────────────────────
# Yapılandırma
# ─────────────────────────────────────────────────────────────

MODEL      = "llama-3.3-70b-versatile"  
MAX_TOKENS = 1500
MAX_ROUNDS = 3            

# ─────────────────────────────────────────────────────────────
# Sistem Promptları
# ─────────────────────────────────────────────────────────────

SOLVER_SYSTEM = """Sen deneyimli bir veri bilimcisi ve matematikçisin.
Görevin: Verilen problemi adım adım analiz et ve çöz.

Her yanıtında şu yapıyı kullan:
1. PROBLEM ANALİZİ: Problemin ne olduğunu kısaca açıkla
2. ÇÖZÜM YAKLAŞIMI: Hangi yöntemi kullanacağını ve neden seçtiğini belirt
3. PYTHON KODU: Çalışır Python kodu yaz (```python bloğu içinde)
4. SONUÇ VE YORUM: Sonucu sayısal olarak ver ve yorumla

Kurallar:
- Kodun doğru ve çalışır olmasına özen göster
- Kullandığın kütüphaneleri belirt (numpy, scipy, matplotlib vb.)
- Türkçe açıkla
"""

CHECKER_SYSTEM = """Sen titiz bir akademisyen ve kod inceleyicisisin.
Görevin: Çözücü ajanın verdiği yanıtı eleştirel gözle incele.

Her incelemende şunları kontrol et:
1. MATEMATİKSEL DOĞRULUK: Formüller, dağılımlar, parametreler doğru mu?
2. KOD KALİTESİ: Kod mantıklı mı, hatalar var mı?
3. SONUÇ TUTARLILIĞI: Sonuç beklenen aralıkta mı?
4. EKSİKLER: Gözden kaçan önemli nokta var mı?

Yanıt formatı:
- DURUM: ONAYLANDI ✅ veya DÜZELTME GEREKİYOR ⚠️
- BULGULAR: Bulduğun sorunlar veya onaylar
- ÖNERİLER: Varsa düzeltme/iyileştirme önerileri
- DÜZELTME KODU: Eğer kod değişmesi gerekiyorsa yeni kodu yaz

Türkçe yanıt ver. Gereksiz eleştiri yapma, sadece gerçek sorunları belirt.
"""

# ─────────────────────────────────────────────────────────────
# Agent Sınıfı
# ─────────────────────────────────────────────────────────────

class Agent:
    def __init__(self, name: str, role: str, system_prompt: str, client: Groq):
        self.name          = name
        self.role          = role
        self.system_prompt = system_prompt
        self.client        = client
        self.history       = []   # Konuşma geçmişi

    def chat(self, user_message: str) -> str:
        self.history.append({"role": "user", "content": user_message})

        response = self.client.chat.completions.create(
            model      = MODEL,
            max_tokens = MAX_TOKENS,
            messages   = [{"role": "system", "content": self.system_prompt}] + self.history
        )

        reply = response.choices[0].message.content
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def reset(self):
        self.history = []


# ─────────────────────────────────────────────────────────────
# Yardımcı Fonksiyonlar
# ─────────────────────────────────────────────────────────────

def print_separator(char="─", width=60):
    print(char * width)

def print_agent_header(agent: Agent):
    print_separator("═")
    print(f"  🤖 {agent.name} ({agent.role})")
    print_separator("═")

def print_round_header(round_num: int, total: int):
    print_separator()
    print(f"  🔄 TUR {round_num}/{total}")
    print_separator()

def extract_code(text: str) -> str:
    """Yanıttan Python kodunu çıkar"""
    pattern = r"```python\n?(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    return matches[-1].strip() if matches else ""

def is_approved(checker_response: str) -> bool:
    """Kontrolcü onayladı mı?"""
    return "ONAYLANDI" in checker_response and "DÜZELTME GEREKİYOR" not in checker_response


# ─────────────────────────────────────────────────────────────
# Multi-Agent Çözüm Akışı
# ─────────────────────────────────────────────────────────────

def solve_with_agents(problem: str, solver: Agent, checker: Agent) -> dict:
    """
    Akış:
    1. Çözücü → problemi çöz
    2. Kontrolcü → çözümü incele
    3. Onaylandıysa bitir, değilse çözücüye geri bildir → tekrarla
    """
    print(f"\n PROBLEM:\n{problem}\n")
    print_separator("═", 60)

    solver.reset()
    checker.reset()

    solver_response  = ""
    checker_response = ""
    final_code       = ""
    approved         = False

    for round_num in range(1, MAX_ROUNDS + 1):
        print_round_header(round_num, MAX_ROUNDS)

        # ── Tur 1: İlk çözüm ──────────────────────────────
        if round_num == 1:
            prompt = f"Şu problemi çöz:\n\n{problem}"
        else:
            # Sonraki turlar: kontrolcü geri bildirimi ile birlikte
            prompt = (
                f"Orijinal problem:\n{problem}\n\n"
                f"Kontrolcünün geri bildirimi:\n{checker_response}\n\n"
                f"Lütfen belirtilen sorunları düzelterek yeni bir çözüm sun."
            )

        print_agent_header(solver)
        print(" Çözüm üretiliyor...\n")
        solver_response = solver.chat(prompt)
        print(solver_response)

        # Kodu çıkar
        code = extract_code(solver_response)
        if code:
            final_code = code

        # ── Kontrolcü inceliyor ───────────────────────────
        print()
        print_agent_header(checker)
        print(" Çözüm inceleniyor...\n")

        check_prompt = (
            f"Şu problemi çözmeye çalışıyoruz:\n{problem}\n\n"
            f"Çözücü ajanın yanıtı:\n{solver_response}\n\n"
            f"Bu çözümü incele ve değerlendir."
        )
        checker_response = checker.chat(check_prompt)
        print(checker_response)

        # Onay kontrolü
        approved = is_approved(checker_response)
        if approved:
            print(f"\n Tur {round_num}'de onaylandı!")
            break
        elif round_num < MAX_ROUNDS:
            print(f"\n  Tur {round_num}: Düzeltme gerekiyor, bir sonraki tura geçiliyor...")

    return {
        "problem"         : problem,
        "final_solution"  : solver_response,
        "checker_verdict" : checker_response,
        "final_code"      : final_code,
        "approved"        : approved,
        "rounds"          : round_num,
    }


def print_summary(result: dict):
    """Özet raporu yazdır"""
    print_separator("═", 60)
    print("  📊 ÖZET RAPOR")
    print_separator("═", 60)
    print(f"  Durum    : {'✅ Onaylandı' if result['approved'] else '⚠️  Max tur aşıldı'}")
    print(f"  Tur sayısı: {result['rounds']}/{MAX_ROUNDS}")

    if result["final_code"]:
        print("\n  📌 ÇALIŞTIRILABILIR SON KOD:")
        print_separator()
        print(result["final_code"])
        print_separator()

        # Kodu kaydet
        with open("solution.py", "w", encoding="utf-8") as f:
            f.write("# Multi-Agent LLM tarafından üretilen çözüm\n\n")
            f.write(result["final_code"])
        print("  💾 Kod 'solution.py' dosyasına kaydedildi.")
    print_separator("═", 60)


# ─────────────────────────────────────────────────────────────
# Ana Program
# ─────────────────────────────────────────────────────────────

def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║         Multi-Agent LLM Problem Çözüm Sistemi           ║")
    print("║   Ajan 1: Çözücü  |  Ajan 2: Kontrolcü                  ║")
    print("╚══════════════════════════════════════════════════════════╝\n")

    # API Key
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        print("Groq API key girin (gsk_... ile başlar):")
        print("Key almak için: https://console.groq.com → API Keys → Create\n")
        api_key = input("API Key > ").strip()
        if not api_key:
            print("❌ API key boş olamaz!")
            return

    client = Groq(api_key=api_key)

    # Ajanları oluştur
    solver  = Agent("ÇÖZÜCÜ AJAN",    "Problem Çözme & Kod Yazma", SOLVER_SYSTEM,  client)
    checker = Agent("KONTROLCÜ AJAN", "Doğrulama & Kalite Kontrol", CHECKER_SYSTEM, client)

    print(f"✅ Ajanlar hazır | Model: {MODEL} | Max tur: {MAX_ROUNDS}\n")

    # Örnek problemler
    ORNEK_PROBLEMLER = [
        "Bir devlet hastanesinin acil servisine saatte ortalama 150 hasta gelmektedir. Belirli bir saat diliminde 170 hasta gelme olasılığını Poisson dağılımı ile hesapla ve dağılım grafiğini çiz.",
        "Bir fabrikada üretilen ürünlerin ağırlığı ortalama 500g, standart sapma 20g olan normal dağılım göstermektedir. Rastgele seçilen bir ürünün 520g ile 560g arasında olma olasılığını hesapla.",
        "100 elemanlı bir dizide bubble sort algoritmasının kaç karşılaştırma yaptığını hesapla ve O(n²) karmaşıklığını görselleştir.",
    ]

    while True:
        print("\n─── Seçenekler ───────────────────────────────────────────")
        print("  1. Kendi problemini gir")
        print("  2. Örnek: Poisson dağılımı (hastane problemi)")
        print("  3. Örnek: Normal dağılım (fabrika problemi)")
        print("  4. Örnek: Bubble sort karmaşıklığı")
        print("  5. Çıkış")
        print("──────────────────────────────────────────────────────────")
        choice = input("Seçim > ").strip()

        if choice == "1":
            print("\nProblemi girin (bitirmek için boş satır + Enter):")
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            problem = "\n".join(lines).strip()
            if not problem:
                print("❌ Problem boş!")
                continue

        elif choice in ("2", "3", "4"):
            problem = ORNEK_PROBLEMLER[int(choice) - 2]
            print(f"\n📋 Seçilen problem: {problem}")

        elif choice == "5":
            print("\nÇıkılıyor...")
            break
        else:
            print("Geçersiz seçim.")
            continue

        try:
            result = solve_with_agents(problem, solver, checker)
            print_summary(result)
        except Exception as e:
            print(f"\n❌ Hata oluştu: {e}")
            print("API key doğru mu? İnternet bağlantısı var mı?")


if __name__ == "__main__":
    main()