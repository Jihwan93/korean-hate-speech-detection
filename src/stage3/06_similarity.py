import os
from config import DATA_DIR
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def verify_data_similarity():
    test1_df = pd.read_excel(os.path.join(DATA_DIR, "test.xlsx"))
    test2_df = pd.read_excel(os.path.join(DATA_DIR, "test2.xlsx"))

    test1_comments = test1_df['comments'].fillna("").tolist()
    test2_comments = test2_df['comments'].fillna("").tolist()

    vectorizer = TfidfVectorizer(ngram_range=(1, 2)) 
    tfidf_matrix_1 = vectorizer.fit_transform(test1_comments)
    tfidf_matrix_2 = vectorizer.transform(test2_comments)
    
    cos_sim = cosine_similarity(tfidf_matrix_2, tfidf_matrix_1)
    max_cos_sim = cos_sim.max(axis=1) 
    
    avg_cosine = np.mean(max_cos_sim)

    def jaccard_similarity(str1, str2):
        s1 = set(str1.split())
        s2 = set(str2.split())
        if not s1 or not s2: return 0.0
        return len(s1 & s2) / len(s1 | s2)

    max_jaccard_list = []
    for t2_sent in test2_comments:
        max_val = max([jaccard_similarity(t2_sent, t1_sent) for t1_sent in test1_comments])
        max_jaccard_list.append(max_val)
    
    avg_jaccard = np.mean(max_jaccard_list)

    print("\n[유사도 검증 결과]")
    print(f"1. 평균 코사인 유사도: {avg_cosine:.4f}")
    print(f"2. 평균 자카드 유사도: {avg_jaccard:.4f}")

verify_data_similarity()
