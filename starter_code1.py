# -*- coding: utf-8 -*-
# Assignment 1: Apriori Algorithm for Frequent Itemset Mining and Association Rules

# NOTE: You may use any Python library you want to complete this assignment.
# However you cannot use any library that implements the Apriori algorithm or association rule mining.

import urllib.request
import os

# NOTE: You may not change the name of any of the functions or their arguments lest you tempt the autograder,
# however you may add as many additional helper functions as you like.

# NOTE: You may assume that all items in the dataset are integers.
# You may also assume that the dataset is a list of lists, where each list is a transaction.

# Function to download and load the retail dataset
def load_retail_dataset(url="http://fimi.uantwerpen.be/data/retail.dat", filename="retail.dat"):
    """Download and load the retail dataset from the given URL."""
    if not os.path.exists(filename):
        urllib.request.urlretrieve(url, filename)
    
    dataset = []
    with open(filename, 'r') as file:
        for line in file:
            transaction = [int(item) for item in line.strip().split()]
            if transaction:
                dataset.append(transaction)
    
    return dataset

# Helper function to count support for itemsets
def count_support(itemset, dataset):
    """Count how many transactions contain the given itemset"""
    count = 0
    for transaction in dataset:
        if all(item in transaction for item in itemset):
            count += 1
    return count

# Helper function to generate candidate itemsets of size k from frequent itemsets of size k-1
def generate_candidates(frequent_sets_k_minus_1, k):
    """Generate candidate itemsets of size k from frequent itemsets of size k-1"""
    candidates = []
    n = len(frequent_sets_k_minus_1)
    
    for i in range(n):
        for j in range(i + 1, n):
            # Join step: merge two itemsets if they differ only in the last element
            itemset1 = frequent_sets_k_minus_1[i]
            itemset2 = frequent_sets_k_minus_1[j]
            
            if len(itemset1) == len(itemset2) == k - 1:
                # Check if they can be joined (differ only in last element)
                if itemset1[:-1] == itemset2[:-1] and itemset1[-1] < itemset2[-1]:
                    candidate = itemset1 + [itemset2[-1]]
                    candidates.append(candidate)
    
    return candidates

# Helper function to check if all subsets of size k-1 are frequent
def has_infrequent_subset(candidate, frequent_sets_k_minus_1, k):
    """Check if all subsets of size k-1 of the candidate are frequent"""
    if k == 1:
        return False  # No subsets to check for 1-itemsets
    
    # Generate all subsets of size k-1
    subsets = []
    for i in range(len(candidate)):
        subset = candidate[:i] + candidate[i+1:]
        subsets.append(subset)
    
    # Check if all subsets are in frequent_sets_k_minus_1
    for subset in subsets:
        if subset not in frequent_sets_k_minus_1:
            return True
    return False

# Implement the Apriori algorithm for frequent itemset mining
# dataset: A list of lists, where each list is a transaction
# min_support: The minimum support threshold for an itemset to be considered frequent
# Returns: A list of lists, where each list is a frequent itemset
def apriori(dataset, min_support) -> list:
    frequent_sets = []
    
    # Step 1: Find frequent 1-itemsets
    item_counts = {}
    for transaction in dataset:
        for item in transaction:
            item_counts[item] = item_counts.get(item, 0) + 1
    
    # Add frequent 1-itemsets
    frequent_1_itemsets = []
    for item, count in item_counts.items():
        if count >= min_support:
            itemset = [item]
            frequent_1_itemsets.append(itemset)
            frequent_sets.append(itemset)
    
    # Sort itemsets for consistent ordering
    frequent_1_itemsets.sort()
    
    # Step 2: Iteratively find frequent k-itemsets
    k = 2
    current_frequent_sets = frequent_1_itemsets
    
    while current_frequent_sets:
        # Generate candidates
        candidates = generate_candidates(current_frequent_sets, k)
        
        # Prune candidates and count support
        next_frequent_sets = []
        for candidate in candidates:
            # Prune step: check if all subsets are frequent
            if not has_infrequent_subset(candidate, current_frequent_sets, k):
                # Count support for this candidate
                support_count = count_support(candidate, dataset)
                if support_count >= min_support:
                    next_frequent_sets.append(candidate)
                    frequent_sets.append(candidate)
        
        # Sort for consistent ordering
        next_frequent_sets.sort()
        current_frequent_sets = next_frequent_sets
        k += 1
    
    return frequent_sets

# Helper function to generate all possible non-empty subsets
def generate_subsets(itemset):
    """Generate all possible non-empty subsets of an itemset"""
    from itertools import combinations
    subsets = []
    for r in range(1, len(itemset)):
        for subset in combinations(itemset, r):
            subsets.append(list(subset))
    return subsets

# Implement the generation of association rules from frequent itemsets
# dataset: A list of lists, where each list is a transaction
# frequent_sets: A list of lists, where each list is a frequent itemset, this is the output of the apriori function
# min_confidence: The minimum confidence threshold for a rule to be considered interesting
# Returns: A list of tuples, where each tuple is a rule of the form (antecedent, consequent)
# i.e ([1], [3, 5]) means 1 -> 3, 5
def generate_association_rules(dataset, frequent_sets, min_confidence) -> list:
    rules = []
    
    # Create a set of frequent itemsets for quick lookup
    frequent_sets_set = set(tuple(itemset) for itemset in frequent_sets)
    
    # For each frequent itemset with size >= 2
    for itemset in frequent_sets:
        if len(itemset) >= 2:
            # Generate all possible antecedents (non-empty proper subsets)
            antecedents = generate_subsets(itemset)
            
            for antecedent in antecedents:
                # Calculate consequent
                consequent = [item for item in itemset if item not in antecedent]
                
                # Check if the antecedent is frequent
                if tuple(antecedent) in frequent_sets_set:
                    # Calculate confidence: support(itemset) / support(antecedent)
                    itemset_support = count_support(itemset, dataset)
                    antecedent_support = count_support(antecedent, dataset)
                    
                    if antecedent_support > 0:
                        confidence = itemset_support / antecedent_support
                        
                        if confidence >= min_confidence:
                            rules.append((antecedent, consequent))
    
    return rules

if __name__ == "__main__":
    # Example dataset test
    dataset = [[1, 3, 4],
               [2, 3, 5],
               [1, 2, 3, 5],
               [2, 5],
               [1, 3, 5]]
    min_support = 2
    min_confidence = 0.6

    frequent_sets = apriori(dataset, min_support)
    association_rules = generate_association_rules(dataset, frequent_sets, min_confidence)

    print("Frequent Itemsets:")
    for itemset in frequent_sets:
        print(itemset)

    print("\nAssociation Rules:")
    for rule in association_rules:
        print(rule)

    # Expected output when both functions are correct and min_support = 2 and min_confidence = 0.6:
    # Frequent Itemsets:
    # [1]
    # [2]
    # [3]
    # [5]
    # [1, 3]
    # [1, 5]
    # [2, 3]
    # [2, 5]
    # [3, 5]
    # [1, 3, 5]
    # [2, 3, 5]

    # Association Rules:
    # ([1], [3])
    # ([3], [1])
    # ([1], [5])
    # ([2], [3])
    # ([2], [5])
    # ([5], [2])
    # ([3], [5])
    # ([5], [3])
    # ([1], [3, 5])
    # ([1, 3], [5])
    # ([1, 5], [3])
    # ([3, 5], [1])
    # ([2], [3, 5])
    # ([2, 3], [5])
    # ([2, 5], [3])
    # ([3, 5], [2])
    
    # Retail dataset analysis
    print("\n" + "="*50)
    print("Retail Dataset Analysis (88,000+ transactions):")
    
    retail_dataset = load_retail_dataset()
    print(f"Loaded {len(retail_dataset)} transactions")
    
    min_support_retail = 1000
    min_confidence_retail = 0.6
    
    retail_frequent_sets = apriori(retail_dataset, min_support_retail)
    retail_rules = generate_association_rules(retail_dataset, retail_frequent_sets, min_confidence_retail)
    
    print(f"\nFound {len(retail_frequent_sets)} frequent itemsets (min_support={min_support_retail})")
    print("All frequent itemsets:")
    for i, itemset in enumerate(retail_frequent_sets):
        print(f"{i+1}. {itemset}")
    
    print(f"\nFound {len(retail_rules)} association rules (min_confidence={min_confidence_retail})")
    print("All association rules:")
    for rule in retail_rules:
        antecedent, consequent = rule
        print(f"({antecedent}, {consequent})")


#Here is our code output for all 88,162 transactions with min_support = 1000 and min_confidence = 0.6:
#it take approxmilate 1-3 minutes to run.

# PS C:\Users\admin>    cd C:\Users\admin\Downloads                            
# PS C:\Users\admin\Downloads> python starter_code1.py
# Frequent Itemsets:
# [1]
# [3]
# [2]
# [5]
# [1, 3]
# [1, 5]
# [2, 3]
# [2, 5]
# [3, 5]
# [1, 3, 5]
# [2, 3, 5]

# Association Rules:
# ([1], [3])
# ([3], [1])
# ([1], [5])
# ([2], [3])
# ([2], [5])
# ([5], [2])
# ([3], [5])
# ([5], [3])
# ([1], [3, 5])
# ([1, 3], [5])
# ([1, 5], [3])
# ([3, 5], [1])
# ([2], [3, 5])
# ([2, 3], [5])
# ([2, 5], [3])
# ([3, 5], [2])

# ==================================================
# Retail Dataset Analysis (88,000+ transactions):
# Loaded 88162 transactions

# Found 135 frequent itemsets (min_support=1000)
# All frequent itemsets:
# 1. [9]
# 2. [19]
# 3. [32]
# 4. [36]
# 5. [37]
# 6. [38]
# 7. [39]
# 8. [41]
# 9. [48]
# 10. [49]
# 11. [60]
# 12. [65]
# 13. [78]
# 14. [79]
# 15. [89]
# 16. [101]
# 17. [110]
# 18. [117]
# 19. [123]
# 20. [147]
# 21. [161]
# 22. [170]
# 23. [185]
# 24. [201]
# 25. [225]
# 26. [237]
# 27. [249]
# 28. [255]
# 29. [270]
# 30. [271]
# 31. [286]
# 32. [301]
# 33. [310]
# 34. [338]
# 35. [413]
# 36. [438]
# 37. [475]
# 38. [533]
# 39. [548]
# 40. [589]
# 41. [592]
# 42. [604]
# 43. [677]
# 44. [740]
# 45. [824]
# 46. [1004]
# 47. [1146]
# 48. [1327]
# 49. [1393]
# 50. [2238]
# 51. [12925]
# 52. [13041]
# 53. [14098]
# 54. [15832]
# 55. [16010]
# 56. [16217]
# 57. [32, 38]
# 58. [32, 39]
# 59. [32, 41]
# 60. [32, 48]
# 61. [36, 38]
# 62. [36, 39]
# 63. [36, 48]
# 64. [37, 38]
# 65. [38, 39]
# 66. [38, 41]
# 67. [38, 48]
# 68. [38, 110]
# 69. [38, 170]
# 70. [38, 286]
# 71. [39, 41]
# 72. [39, 48]
# 73. [39, 65]
# 74. [39, 79]
# 75. [39, 89]
# 76. [39, 101]
# 77. [39, 110]
# 78. [39, 147]
# 79. [39, 170]
# 80. [39, 225]
# 81. [39, 237]
# 82. [39, 255]
# 83. [39, 270]
# 84. [39, 271]
# 85. [39, 310]
# 86. [39, 413]
# 87. [39, 438]
# 88. [39, 475]
# 89. [39, 1327]
# 90. [39, 2238]
# 91. [41, 48]
# 92. [48, 65]
# 93. [48, 89]
# 94. [48, 101]
# 95. [48, 110]
# 96. [48, 147]
# 97. [48, 170]
# 98. [48, 225]
# 99. [48, 237]
# 100. [48, 255]
# 101. [48, 271]
# 102. [48, 310]
# 103. [48, 413]
# 104. [48, 438]
# 105. [48, 475]
# 106. [32, 38, 39]
# 107. [32, 38, 48]
# 108. [32, 39, 41]
# 109. [32, 39, 48]
# 110. [32, 41, 48]
# 111. [36, 38, 39]
# 112. [36, 38, 48]
# 113. [36, 39, 48]
# 114. [38, 39, 41]
# 115. [38, 39, 48]
# 116. [38, 39, 110]
# 117. [38, 39, 170]
# 118. [38, 41, 48]
# 119. [38, 48, 110]
# 120. [38, 48, 170]
# 121. [39, 41, 48]
# 122. [39, 48, 65]
# 123. [39, 48, 89]
# 124. [39, 48, 110]
# 125. [39, 48, 170]
# 126. [39, 48, 225]
# 127. [39, 48, 237]
# 128. [39, 48, 310]
# 129. [39, 48, 475]
# 130. [32, 38, 39, 48]
# 131. [32, 39, 41, 48]
# 132. [36, 38, 39, 48]
# 133. [38, 39, 41, 48]
# 134. [38, 39, 48, 110]
# 135. [38, 39, 48, 170]

# Found 84 association rules (min_confidence=0.6)
# All association rules:
# ([36], [38])
# ([36], [39])
# ([37], [38])
# ([38], [39])
# ([110], [38])
# ([170], [38])
# ([286], [38])
# ([41], [39])
# ([48], [39])
# ([65], [39])
# ([79], [39])
# ([89], [39])
# ([101], [39])
# ([110], [39])
# ([147], [39])
# ([170], [39])
# ([225], [39])
# ([237], [39])
# ([255], [39])
# ([270], [39])
# ([271], [39])
# ([310], [39])
# ([413], [39])
# ([438], [39])
# ([475], [39])
# ([1327], [39])
# ([2238], [39])
# ([41], [48])
# ([89], [48])
# ([255], [48])
# ([310], [48])
# ([413], [48])
# ([475], [48])
# ([32, 38], [39])
# ([32, 41], [39])
# ([32, 39], [48])
# ([32, 48], [39])
# ([32, 41], [48])
# ([36], [38, 39])
# ([36, 38], [39])
# ([36, 39], [38])
# ([36, 48], [38])
# ([36, 48], [39])
# ([38, 41], [39])
# ([38, 48], [39])
# ([110], [38, 39])
# ([38, 110], [39])
# ([39, 110], [38])
# ([170], [38, 39])
# ([38, 170], [39])
# ([39, 170], [38])
# ([38, 41], [48])
# ([48, 110], [38])
# ([48, 170], [38])
# ([39, 41], [48])
# ([41, 48], [39])
# ([39, 65], [48])
# ([48, 65], [39])
# ([39, 89], [48])
# ([48, 89], [39])
# ([48, 110], [39])
# ([48, 170], [39])
# ([48, 225], [39])
# ([39, 237], [48])
# ([48, 237], [39])
# ([39, 310], [48])
# ([48, 310], [39])
# ([39, 475], [48])
# ([48, 475], [39])
# ([32, 38, 39], [48])
# ([32, 38, 48], [39])
# ([32, 39, 41], [48])
# ([32, 41, 48], [39])
# ([36, 48], [38, 39])
# ([36, 38, 48], [39])
# ([36, 39, 48], [38])
# ([38, 39, 41], [48])
# ([38, 41, 48], [39])
# ([48, 110], [38, 39])
# ([38, 48, 110], [39])
# ([39, 48, 110], [38])
# ([48, 170], [38, 39])
# ([38, 48, 170], [39])
# ([39, 48, 170], [38])
# PS C:\Users\admin\Downloads> #