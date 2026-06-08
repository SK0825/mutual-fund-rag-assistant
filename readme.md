# Mutual Fund Scheme Information Assistant

## Project Overview

The Mutual Fund Scheme Information Assistant is a Retrieval-Augmented Generation (RAG) application that allows users to ask questions about mutual fund documents and receive context-aware answers with source citations.

The system uses Scheme Information Documents (SID) and Key Information Memorandums (KIM) as its knowledge base.

Instead of relying solely on a Large Language Model (LLM), the application retrieves relevant information from mutual fund documents and then generates answers based on the retrieved content.

---

## Problem Statement

Mutual fund documents such as SID and KIM contain important information regarding:

* Investment objective
* Risk factors
* Asset allocation
* Minimum investment amount
* Exit load
* Expenses and fees
* Scheme features

These documents are lengthy and difficult for investors to navigate manually.

The objective of this project is to build an AI-powered assistant that can answer user questions directly from official mutual fund documents.

---

## Project Architecture

PDF Documents (SID + KIM)
↓
Text Extraction
↓
Chunking
↓
Embeddings
↓
FAISS Vector Database
↓
Semantic Retrieval
↓
Gemini LLM
↓
Answer + Source Citations

---

## Technologies Used

* Python
* Streamlit
* Sentence Transformers
* FAISS
* Google Gemini
* PyMuPDF
* NumPy

---

## Features

* Question-answering over mutual fund documents
* Retrieval-Augmented Generation (RAG)
* Semantic search using embeddings
* Source citations
* Metadata-aware filtering
* SID-only retrieval
* KIM-only retrieval
* Combined document search
* Streamlit user interface

---

## Current Dataset

### Fund

Parag Parikh Flexi Cap Fund

### Documents

* Scheme Information Document (SID)
* Key Information Memorandum (KIM)

---

## Example Questions

* What is the investment objective of the scheme?
* What is the minimum application amount?
* What are the risk factors?
* What is the exit load?
* What is the recommended investment horizon?

---

## Future Enhancements

* Multiple mutual fund support
* Fund comparison module
* Hybrid search
* Recommendation engine
* Conversation memory
* ChromaDB integration

---

## Author

Suman Kashyap
PGDM Student
NISM Program on Securities Markets
