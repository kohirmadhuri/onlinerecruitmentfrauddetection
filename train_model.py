"""
Online Recruitment Fraud Detection — LSTM Model Training Script
================================================================
Trains a Bidirectional LSTM model on the Kaggle fake_job_postings.csv dataset
and saves artifacts (lstm_model.h5, tokenizer.pkl) for the Flask backend.

Usage:
    .venv\Scripts\python.exe train_model.py
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, Bidirectional, LSTM, Dropout, Dense, SpatialDropout1D
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ─── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ─── Configuration ─────────────────────────────────────────────────────────────
MAX_WORDS    = 30_000   # Vocabulary size for Tokenizer (increased for modern tech terms)
MAX_LENGTH   = 200      # Padding length — MUST match fraud.py
EMBED_DIM    = 64       # Embedding dimension (reduced to prevent memorization)
BATCH_SIZE   = 32
EPOCHS       = 15       # More epochs — EarlyStopping will decide when to stop
VAL_SPLIT    = 0.2
THRESHOLD    = 0.5      # Prediction threshold for fraud class

# Paths
DATASET_PATH    = "fake_job_postings.csv"
MODEL_PATH      = "lstm_model.h5"
TOKENIZER_PATH  = "tokenizer.pkl"

# ─── 1. Load Dataset ───────────────────────────────────────────────────────────
print("=" * 70)
print("STEP 1: Loading Dataset")
print("=" * 70)

df = pd.read_csv(DATASET_PATH)
print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")
print(f"  Target distribution:")
print(f"    Real (0):       {(df['fraudulent'] == 0).sum()}")
print(f"    Fraudulent (1): {(df['fraudulent'] == 1).sum()}")
print(f"    Fraud ratio:    {(df['fraudulent'] == 1).sum() / len(df) * 100:.1f}%")

# ─── 1b. Data Augmentation — Synthetic Fraud Samples ──────────────────────────
print("\n" + "=" * 70)
print("STEP 1b: Augmenting with Synthetic Fraud Samples")
print("=" * 70)

# The Kaggle dataset has 0 samples for crypto scams, mystery shopper scams,
# get-rich-quick schemes, and many modern fraud patterns. We add realistic
# synthetic examples so the model can learn to detect them.

synthetic_fraud = [
    # ── Crypto / Investment Scams ──
    {
        "title": "Crypto Investment Manager",
        "description": "Cryptocurrency investment opportunity guaranteed returns of 100 percent per month. No experience needed minimum investment $500. Send Bitcoin or wire transfer to our secure account. Limited spots available act now! Double your money in 30 days risk free guaranteed. We have helped thousands of people become millionaires through our proprietary trading algorithm.",
        "requirements": "No experience required. Must have a Bitcoin wallet or bank account for wire transfers.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Bitcoin Trading Specialist - Earn $10000 Weekly",
        "description": "Join our elite Bitcoin trading team and earn massive returns with zero risk. Our AI-powered trading bot guarantees 500% returns on your initial investment. Simply deposit your funds and watch your money grow automatically. No trading experience necessary. We handle everything for you. Minimum deposit $250 to get started today.",
        "requirements": "None. Just a willingness to earn money.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Blockchain Investment Opportunity - Guaranteed Profits",
        "description": "Invest in our blockchain fund and receive guaranteed daily payouts of 5% on your investment. Our advanced cryptocurrency trading system has never lost money. Join thousands of successful investors who are already making passive income. Send your initial investment via Bitcoin, Ethereum, or wire transfer. Risk free money back guarantee if not satisfied.",
        "requirements": "Must be willing to invest minimum $1000. No experience needed.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Crypto Currency Trader Wanted - Work From Home",
        "description": "Make up to $5000 per day trading cryptocurrency from home. Our proprietary system does all the work for you. No experience in trading or finance required. Just sign up with a minimum deposit and our automated system will generate profits for you 24/7. Guaranteed returns with zero risk. Limited positions available apply now before its too late.",
        "requirements": "Computer with internet access. Bank account or crypto wallet for receiving payments.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Digital Currency Investment Advisor",
        "description": "We are looking for people to join our exclusive digital currency investment club. Earn passive income of $2000 to $8000 weekly by investing in our managed crypto portfolio. Our expert traders have a 100% success rate. No experience necessary we provide full training. Wire transfer or PayPal your investment to get started immediately. Referral bonuses available for recruiting new members.",
        "requirements": "No qualifications needed. Must have funds to invest.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Mystery Shopper / Check Fraud ──
    {
        "title": "Mystery Shopper Position - $5000 Monthly",
        "description": "SECRET SHOPPER JOB - Make $50000 annually! Fortune 500 company seeks mystery shoppers in your area. No interview required. We will send you a check for shopping expenses and you keep a portion as payment. Simply deposit the check we mail you, purchase items for evaluation, and wire the remaining balance back to us. No experience necessary and you get to keep the items you purchase.",
        "requirements": "No experience required. Must have a bank account for depositing checks.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Secret Shopping Evaluator - Immediate Start",
        "description": "Earn $1500 per week as a secret shopper! We need evaluators to visit stores, restaurants, and businesses in your area. We will mail you a certified check to cover your shopping expenses. Simply cash the check at your bank, complete the shopping assignment, and send the remaining funds via Western Union or MoneyGram. No interview needed start immediately after registration.",
        "requirements": "Must have valid ID and active bank account. No prior experience.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Quality Assessment Shopper",
        "description": "Mystery shopping position available nationwide. Receive payment upfront via cashier check. Shop at designated retail locations and evaluate customer service quality. After completing assignments return unused funds through wire transfer. Earn $200 to $500 per assignment. Unlimited assignments available. Must provide personal details including bank account number and routing number for direct deposit setup.",
        "requirements": "Bank account required for payment processing. No experience needed.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Retail Mystery Evaluator - High Pay",
        "description": "Major retail brands are hiring mystery shoppers now! Get paid to shop! You will receive a check in the mail for $3500. Use $500 for your shopping assignment and wire the remaining $3000 back to our office to prove you can follow instructions. This is a trust exercise. Keep the $500 plus all merchandise you purchase. Send us your full name, address, phone, and bank details to enroll.",
        "requirements": "Must be 18 or older. Must have checking account.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Get Rich Quick Schemes ──
    {
        "title": "Earn $5000 Daily With Zero Effort",
        "description": "GET RICH QUICK! Earn $2000 to $5000 daily with zero effort! No job experience needed. Just sit at home and make money. We provide all training materials. All you need is a bank account and PayPal. Start earning immediately. Our system is fully automated. Thousands of people are already making money with our program. Don't miss this opportunity of a lifetime!",
        "requirements": "No experience or education required. Must have internet access.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Make Money Online - No Skills Required",
        "description": "Incredible income opportunity! Make $3000 per day from your phone or laptop. No special skills, degrees, or experience needed. Our revolutionary system generates income automatically 24 hours a day 7 days a week. Just follow our simple 3 step process and start seeing money in your account within 24 hours. Limited spots available. Pay a small activation fee of $49 to get started.",
        "requirements": "None. A smartphone or computer with internet.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Unlimited Income From Home - Start Today",
        "description": "Are you tired of working hard for little pay? Our exclusive online money making system will change your life forever! Earn unlimited passive income with minimal effort. No selling, no cold calling, no experience needed. Our automated profit system deposits money directly into your bank account every single day. Join now for a one-time fee of $99 and start your journey to financial freedom.",
        "requirements": "No requirements. Anyone can do this.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Financial Freedom Opportunity - Guaranteed Income",
        "description": "Stop working for someone else! Our proven money making system guarantees you will earn at least $10000 per month or your money back. No education or experience required. Work from anywhere in the world. Our system is completely automated and does all the work for you. Just set it up once and collect your earnings daily. Thousands of success stories. Send $75 registration fee to begin.",
        "requirements": "None. Must have desire to earn money.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Work From Home Scams ──
    {
        "title": "Work From Home - $3000 Weekly Guaranteed",
        "description": "Make $3000 per week working from home! No experience needed! Work from your couch and earn unlimited income. Our company is hiring people to process payments. Receive money into your personal bank account and transfer funds to designated accounts. No background check required! Send us your bank details and a copy of your ID to get started immediately.",
        "requirements": "Must have a bank account. No education or experience required.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Home Based Income - Immediate Start",
        "description": "URGENT HIRING! Work from home opportunity that pays $500 to $1000 daily! No interview or resume required. Perfect for stay at home parents and students. Simply receive packages at your home address and reship them to international customers. We provide all shipping labels and supplies. Apply now by sending your home address, phone number, and photo ID.",
        "requirements": "Home address for receiving packages. Valid photo ID.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Online Income Specialist - No Experience",
        "description": "Make money online from the comfort of your home! Earn $2500 weekly by completing simple tasks on your computer. No special skills required. We train you on everything. Tasks include data processing, form filling, and payment transfers. You will need to provide your bank account information for direct deposit of your earnings. Start earning within 48 hours of signup!",
        "requirements": "Computer with internet. Bank account for payments.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Remote Payment Processor - High Income",
        "description": "We are looking for remote payment processors to handle financial transactions from home. Receive funds into your personal account and forward them using wire transfer or cryptocurrency. Earn 10% commission on every transaction. No experience necessary. Flexible hours and unlimited earning potential. Must be willing to use your personal bank account for transactions.",
        "requirements": "Active bank account. Must be available to process payments daily.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Phishing / Data Harvesting Scams ──
    {
        "title": "Administrative Assistant - Remote Position",
        "description": "We are hiring an administrative assistant. This is a fully remote position. To apply please send your full resume along with your social security number, date of birth, bank account details, and a scanned copy of your drivers license. We need this information to process your employment paperwork before the interview. Salary is $5000 monthly paid weekly via direct deposit.",
        "requirements": "Must provide SSN, bank details, and government ID before interview.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Data Entry Clerk - Immediate Hire",
        "description": "URGENT: Data entry clerk needed immediately. No interview process. You are hired! To get started we just need your personal information for payroll setup. Please email your social security number, bank routing number and account number, date of birth, and a photo of your ID to hr-onboarding@gmail.com. You will start receiving assignments within 24 hours of submitting your information.",
        "requirements": "Must submit personal financial information before starting.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Virtual Assistant - Start Immediately",
        "description": "Virtual assistant position available. Work from home handling emails, scheduling, and data entry. Pay is $35 per hour. To process your application quickly please provide your banking information including routing and account numbers, your social security number, and a copy of your passport or drivers license. We will set up your direct deposit and you can start working tomorrow.",
        "requirements": "Must provide all personal and banking information upfront.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── MLM / Pyramid Schemes ──
    {
        "title": "Independent Business Owner - Unlimited Income",
        "description": "Become your own boss! Join our network of successful entrepreneurs and build your own business from home. Earn money by selling our premium health products and recruiting new team members. The more people you recruit the more you earn! Starter kit costs only $299 but the income potential is unlimited. Top earners make over $50000 per month. No business experience required we provide full training.",
        "requirements": "Must purchase starter kit for $299. Must be willing to recruit.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Network Marketing Leader Wanted",
        "description": "Join the fastest growing network marketing company and earn six figures from home! Build your downline and earn commissions on every sale made by your team. Initial investment of $500 for product inventory. Earn bonuses for every new member you recruit into the program. No cap on earnings! This is not a job it is a business opportunity that will change your life forever.",
        "requirements": "Initial product purchase of $500 required. Must recruit new members.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Health and Wellness Business Opportunity",
        "description": "Ground floor opportunity in health and wellness industry! Be one of the first to join our revolutionary compensation plan. Earn money through product sales and team building. For every person you bring in you earn a percentage of their sales and the sales of everyone they bring in. Buy your starter package for $199 and start building your empire today. Six figure income guaranteed within 12 months if you follow our system.",
        "requirements": "Must invest $199 for starter package. Must attend weekly recruiting calls.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Advance Fee / Fake Employer Scams ──
    {
        "title": "Customer Service Representative - Remote",
        "description": "Congratulations you have been selected for a customer service position! No interview necessary. Your salary will be $4000 per month. To secure your position you must pay a refundable training fee of $200 and a background check fee of $150. Please send payment via Zelle, Venmo, or gift cards to complete your onboarding. Your training materials will be shipped after payment is received.",
        "requirements": "Must pay $350 in fees before starting. No experience needed.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Government Data Entry Job - Guaranteed Position",
        "description": "Federal government data entry position available. Work from home for a government agency. Salary $52000 per year with full benefits. To apply you must pay a non-refundable application processing fee of $75 and an equipment deposit of $250. We will ship you a laptop and all necessary equipment after payment. This is a guaranteed position no interviews needed. Send payment via Western Union.",
        "requirements": "Must pay application and equipment fees totaling $325.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Online Tutor - Work From Home High Pay",
        "description": "Online tutoring position paying $50 per hour. Work your own hours and teach students from around the world. Before you can start you need to purchase our certified teaching software package for $399. This is a one-time investment that you will earn back within your first week of tutoring. Also need your bank details for payment processing. Send fees via PayPal or cryptocurrency.",
        "requirements": "Must buy software package for $399. Provide bank info for payment.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Package Reshipping / Money Mule Scams ──
    {
        "title": "Shipping Coordinator - Work From Home",
        "description": "International shipping company needs home-based shipping coordinators. Receive packages at your home address and reship them to international destinations. All shipping costs are prepaid. Earn $25 per package reshipped. Process 5 to 10 packages per day for a weekly income of $875 to $1750. No experience required. Must provide your home address and photo ID to get started.",
        "requirements": "Must use home address for receiving merchandise. Valid ID required.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Package Inspection Agent",
        "description": "Quality control company hiring package inspectors to work from home. Receive merchandise at your address, inspect for damage, and forward to final destination. We pay $30 per inspection plus you keep any damaged items. Average agents inspect 5-10 packages daily earning $750-$1500 weekly. Apply by sending your mailing address, phone number, and a scan of your drivers license.",
        "requirements": "Home address for deliveries. Willingness to reship packages.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Fake Check / Overpayment Scams ──
    {
        "title": "Personal Assistant to CEO",
        "description": "Wealthy executive seeks personal assistant. Duties include running errands, purchasing supplies, and managing household expenses. You will receive a check for $4500 each week. Use $1500 for errands and wire the remaining $3000 back to the employer. Keep $1500 as your salary. No interview required just send your name, address, and bank information and a check will be mailed to you immediately.",
        "requirements": "Must have bank account for depositing checks. No experience needed.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Event Planner Assistant - Immediate Hire",
        "description": "Event planning company hiring an assistant. We will send you a certified check for $6000 to purchase supplies for upcoming events. Deposit the check, purchase the required items costing approximately $1000, and wire transfer the remaining $5000 to our vendor accounts. You earn $1000 per assignment. Multiple assignments available each month. Send your personal and banking details to apply.",
        "requirements": "Bank account for check deposits and wire transfers.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Fake Job Board / Registration Scams ──
    {
        "title": "Access Premium Job Listings - Limited Time",
        "description": "Get exclusive access to thousands of high-paying remote jobs not posted anywhere else! Companies like Google, Amazon, and Apple are hiring through our private job board. For a limited time registration is only $49.99 per month. Once registered you get unlimited applications to jobs paying $100,000 or more. Thousands have found their dream jobs through our platform. Sign up now!",
        "requirements": "Must pay monthly subscription fee of $49.99.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Resume Processing Service - Get Hired Fast",
        "description": "Having trouble finding a job? Our professional resume processing service guarantees you will receive job offers within 7 days. We distribute your resume to over 10,000 employers. Service fee is only $99 one time payment. Provide your resume, personal details, social security number for background verification, and payment to get started immediately. Money back guarantee.",
        "requirements": "Must pay $99 service fee and provide SSN for verification.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Fake Remote Tech Jobs ──
    {
        "title": "App Tester - Earn $1000 Per App",
        "description": "We pay people $1000 per app to test mobile applications on their phone. No technical skills needed. Simply download apps, use them for 30 minutes, and submit a short review. Earn $5000 to $10000 per week testing apps from home. To get started you need to purchase our testing toolkit for $199 which includes premium app access and rating templates. Send payment and bank details for direct deposit.",
        "requirements": "Must buy testing toolkit for $199. Smartphone required.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Social Media Influencer Position - $5000 Weekly",
        "description": "Get paid $5000 per week to post on social media! No followers needed. We provide all content and you just post it to your accounts. To get verified as an official brand ambassador pay a one-time verification fee of $150 via gift card or cryptocurrency. After verification you will start receiving weekly payments of $5000 via direct deposit. Unlimited earning potential!",
        "requirements": "Social media accounts. Must pay $150 verification fee.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Lottery / Prize Scams disguised as jobs ──
    {
        "title": "Congratulations - You Won a Job Position",
        "description": "You have been randomly selected from our database for a high-paying remote position! Your starting salary is $75,000 per year. This is not a scam this is a real opportunity from a Fortune 500 company. To claim your position and begin onboarding please pay a small processing fee of $299 via wire transfer or gift cards. Also send your social security number and bank details for payroll setup.",
        "requirements": "Payment of $299 processing fee. SSN and bank info required.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Survey / Task Scams ──
    {
        "title": "Online Survey Taker - $50 Per Survey",
        "description": "Earn $50 for every online survey you complete! Most surveys take only 5 minutes. Complete 20 surveys per day and earn $1000 daily. Companies pay us to gather opinions and we pass the earnings to you. To access our premium survey dashboard pay a one-time membership fee of $29.99. Also provide your bank account number so we can deposit your earnings directly. Start earning today!",
        "requirements": "Membership fee of $29.99. Bank account for direct deposit.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Fake Internship Scams ──
    {
        "title": "Paid Internship - No Experience Needed",
        "description": "Exciting paid internship opportunity at a top company! Earn $2000 per month while learning from industry experts. No prior experience or education required. To secure your spot pay a refundable security deposit of $500 which will be returned after your first month. We also need your social security number, bank account details, and a photo of your ID for HR processing. Positions filling fast!",
        "requirements": "Security deposit of $500. Must provide SSN and bank info.",
        "company_profile": "",
        "fraudulent": 1
    },

    # ── Additional varied scam patterns ──
    {
        "title": "International Payment Agent",
        "description": "Global financial services firm seeks payment agents in all countries. Receive international wire transfers into your personal bank account and forward payments to suppliers minus your 15% commission. Process 3 to 5 transactions daily earning $500 to $2000 per day. No experience or education required. We provide full training on handling funds. Send your bank account details to apply.",
        "requirements": "Personal bank account for receiving and forwarding funds.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Earn Money Watching Videos Online",
        "description": "Get paid $500 per day to watch videos online from home! No experience required. Our partners pay us to increase video views and we share the revenue with you. Simply watch assigned videos and rate them. Average workers earn $3000 to $5000 per week. To access our video platform purchase a premium membership for $79. Provide your PayPal or bank account for daily payouts.",
        "requirements": "Premium membership fee of $79. Internet access.",
        "company_profile": "",
        "fraudulent": 1
    },
    {
        "title": "Car Wrap Advertising - Get Paid to Drive",
        "description": "Earn $500 per week just for driving your car with our advertising wrap! A major energy drink company will pay you to display their brand on your vehicle. To apply you must provide your vehicle registration, drivers license, and bank details. We will mail you a check for $2500 to cover the wrapping costs at a local shop. After getting your car wrapped send the remaining balance back to us via wire transfer.",
        "requirements": "Must own a vehicle. Bank account for check deposit.",
        "company_profile": "",
        "fraudulent": 1
    },
]

# Build a DataFrame from synthetic samples with all necessary columns
aug_rows = []
for s in synthetic_fraud:
    row = {col: "" for col in df.columns}          # blank every column
    row["title"]           = s.get("title", "")
    row["description"]     = s.get("description", "")
    row["requirements"]    = s.get("requirements", "")
    row["company_profile"] = s.get("company_profile", "")
    row["fraudulent"]      = 1
    aug_rows.append(row)

aug_df = pd.DataFrame(aug_rows)
df = pd.concat([df, aug_df], ignore_index=True)

print(f"  Added {len(aug_rows)} synthetic fraud samples")
print(f"  New dataset size: {len(df)}")
print(f"  Updated target distribution:")
print(f"    Real (0):       {(df['fraudulent'] == 0).sum()}")
print(f"    Fraudulent (1): {(df['fraudulent'] == 1).sum()}")
print(f"    Fraud ratio:    {(df['fraudulent'] == 1).sum() / len(df) * 100:.1f}%")

# ─── 2. Text Preprocessing ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 2: Text Preprocessing")
print("=" * 70)


def clean_text(text):
    """Clean text: lowercase, remove HTML tags, remove special characters."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)         # Remove HTML tags
    text = re.sub(r'[^a-z\s]', ' ', text)         # Keep only letters and spaces
    text = re.sub(r'\s+', ' ', text).strip()       # Collapse whitespace
    return text


# Combine text fields: title + description + requirements + company_profile
text_fields = ['title', 'description', 'requirements', 'company_profile']
for col in text_fields:
    df[col] = df[col].fillna('')

df['combined_text'] = (
    df['title'] + ' ' +
    df['description'] + ' ' +
    df['requirements'] + ' ' +
    df['company_profile']
)

# Apply cleaning
df['clean_text'] = df['combined_text'].apply(clean_text)

# Drop any rows where clean_text is empty after cleaning
empty_mask = df['clean_text'].str.strip() == ''
print(f"  Empty texts after cleaning: {empty_mask.sum()} (dropped)")
df = df[~empty_mask].reset_index(drop=True)

print(f"  Final dataset size: {len(df)}")
print(f"  Avg text length: {df['clean_text'].str.len().mean():.0f} characters")
print(f"  Sample cleaned text (first 150 chars):")
print(f"    '{df['clean_text'].iloc[0][:150]}...'")

# ─── 3. Tokenization & Padding ────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 3: Tokenization & Padding")
print("=" * 70)

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
tokenizer.fit_on_texts(df['clean_text'].values)

sequences = tokenizer.texts_to_sequences(df['clean_text'].values)
X = pad_sequences(sequences, maxlen=MAX_LENGTH, padding='post', truncating='post')
y = df['fraudulent'].values

print(f"  Vocabulary size: {len(tokenizer.word_index)}")
print(f"  (Using top {MAX_WORDS} words)")
print(f"  X shape: {X.shape}")
print(f"  y shape: {y.shape}")

# ─── 4. Train-Test Split ──────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 4: Train-Test Split")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=VAL_SPLIT,
    random_state=SEED,
    stratify=y
)

print(f"  Training:  {len(X_train)} samples  (Real: {(y_train==0).sum()}, Fraud: {(y_train==1).sum()})")
print(f"  Testing:   {len(X_test)} samples  (Real: {(y_test==0).sum()}, Fraud: {(y_test==1).sum()})")

# ─── 5. Compute Class Weights ────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 5: Class Weights")
print("=" * 70)

n_real  = (y_train == 0).sum()
n_fraud = (y_train == 1).sum()
# Weight the minority class proportionally
weight_for_0 = 1.0
weight_for_1 = n_real / n_fraud  # ≈ 19.6

class_weight = {0: weight_for_0, 1: weight_for_1}
print(f"  class_weight = {{0: {weight_for_0:.1f}, 1: {weight_for_1:.1f}}}")

# ─── 6. Build Model ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 6: Building Bidirectional LSTM Model")
print("=" * 70)

model = Sequential([
    Embedding(MAX_WORDS, EMBED_DIM, input_length=MAX_LENGTH),
    SpatialDropout1D(0.3),
    Bidirectional(LSTM(64, return_sequences=True, recurrent_dropout=0.2)),
    Dropout(0.5),
    Bidirectional(LSTM(32, recurrent_dropout=0.2)),
    Dropout(0.4),
    Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─── 7. Train ────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 7: Training")
print("=" * 70)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=4,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.15,       # 15% of training data for validation
    class_weight=class_weight,
    callbacks=[early_stop],
    verbose=1
)

# ─── 8. Evaluate ─────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 8: Evaluation on Test Set")
print("=" * 70)

# Get probabilities
y_prob = model.predict(X_test, verbose=0).flatten()

# Apply threshold
y_pred = (y_prob > THRESHOLD).astype(int)

acc       = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)

print(f"\n  Threshold: {THRESHOLD}")
print(f"  Accuracy:  {acc:.4f}  ({acc*100:.1f}%)")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}  (fraud detection rate)")
print(f"  F1-Score:  {f1:.4f}")

print(f"\n  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"                 Predicted Real  Predicted Fraud")
print(f"    Actual Real:   {cm[0][0]:>6}          {cm[0][1]:>6}")
print(f"    Actual Fraud:  {cm[1][0]:>6}          {cm[1][1]:>6}")

print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Real', 'Fraudulent']))

# ─── Quality Gate ─────────────────────────────────────────────────────────────
print("  Quality Gate Checks:")
if acc >= 0.88:
    print(f"    [PASS] Accuracy {acc:.1%} >= 88%")
else:
    print(f"    [WARN] Accuracy {acc:.1%} < 88% -- review model")

if recall >= 0.75:
    print(f"    [PASS] Fraud Recall {recall:.1%} >= 75%")
else:
    print(f"    [WARN] Fraud Recall {recall:.1%} < 75% -- review model")

if acc > 0.97:
    print(f"    [WARN] Accuracy {acc:.1%} > 97% -- possible overfitting!")

# ─── 9. Save Artifacts ───────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 9: Saving Artifacts")
print("=" * 70)

# Save model as .h5
model.save(MODEL_PATH)
print(f"  [OK] Model saved: {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1024 / 1024:.1f} MB)")

# Save tokenizer
with open(TOKENIZER_PATH, 'wb') as f:
    pickle.dump(tokenizer, f)
print(f"  [OK] Tokenizer saved: {TOKENIZER_PATH} ({os.path.getsize(TOKENIZER_PATH) / 1024:.0f} KB)")

# ─── 10. Verify Saved Artifacts ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 10: Verification -- Loading Saved Artifacts")
print("=" * 70)

from tensorflow.keras.models import load_model

loaded_model = load_model(MODEL_PATH)
with open(TOKENIZER_PATH, 'rb') as f:
    loaded_tokenizer = pickle.load(f)

print("  [OK] Model loaded successfully")
print("  [OK] Tokenizer loaded successfully")

# Test predictions with sample inputs
test_samples = [
    ("Make $5000 Per Week From Home! No experience needed! Send your bank details to earn unlimited money now!", "Fraudulent"),
    ("Senior Software Engineer at Google. Requirements: 5+ years Python experience, distributed systems, strong CS fundamentals. Salary: $150,000-$200,000. Location: Mountain View, CA.", "Real"),
    ("URGENT HIRING! Work from home and earn $3000 daily! No interview required. Just send us your ID and bank account details to get started immediately!", "Fraudulent"),
    ("Data Analyst position at Deloitte. We are looking for a skilled analyst with 3+ years experience in SQL, Python, and Tableau. Competitive salary and benefits package.", "Real"),
]

print("\n  Sample Predictions:")
print("  " + "-" * 66)
for text, expected in test_samples:
    cleaned = clean_text(text)
    seq = loaded_tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_LENGTH, padding='post')
    prob = loaded_model.predict(padded, verbose=0)[0][0]
    label = "Fraudulent" if prob > THRESHOLD else "Real"
    status = "[OK]" if label == expected else "[FAIL]"
    print(f"  {status} Prob={prob:.4f} -> {label:11s} (expected: {expected})")
    print(f"    Text: '{text[:80]}...'")
    print()

print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)
