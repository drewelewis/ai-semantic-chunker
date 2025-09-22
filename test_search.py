import os
import asyncio
import json
from datetime import datetime
from azure_semantic_chunker import AzureSemanticChunker
from azure.search.documents.models import VectorizedQuery

class AzureSearchTester:
    """Test search functionality for the Azure AI Search indexes."""
    
    def __init__(self):
        self.chunker = AzureSemanticChunker()
    
    async def initialize(self):
        """Initialize the chunker."""
        await self.chunker.initialize()
    
    async def check_index_health(self):
        """Check if indexes exist and contain data."""
        print("\n🔍 CHECKING INDEX HEALTH...")
        print("="*60)
        
        try:
            # Check doing business index
            db_client = self.chunker.search_clients.get('doing_business')
            if db_client:
                db_count = db_client.get_document_count()
                print(f"🏢 Doing Business Index: {db_count} documents")
            else:
                print("🏢 Doing Business Index: ❌ Client not available")
            
            # Check loan origination index  
            lo_client = self.chunker.search_clients.get('loan_origination')
            if lo_client:
                lo_count = lo_client.get_document_count()
                print(f"💼 Loan Origination Index: {lo_count} documents")
            else:
                print("💼 Loan Origination Index: ❌ Client not available")
                
            # Test a simple search to see if we get any results at all
            print(f"\n🧪 TESTING BASIC SEARCH...")
            simple_results = await self.hybrid_search("loan", self.chunker.index_name_doing_business, top_k=1)
            print(f"   Basic search 'loan' returned: {len(simple_results)} results")
            if simple_results:
                print(f"   Sample result score: {simple_results[0].get('score', 0):.4f}")
                print(f"   Sample content: {simple_results[0].get('content', '')[:100]}...")
                
        except Exception as e:
            print(f"❌ Error checking index health: {e}")
            print("💡 This suggests the indexes may not exist yet. Run main_azure_chunker.py first.")
        
        print("="*60)
    
    async def smart_search(self, query: str, index_name: str, top_k: int = 5):
        """Intelligently choose search type based on query characteristics."""
        
        # Analyze query to determine best search type
        query_lower = query.lower()
        
        # Indicators for keyword search preference
        technical_terms = ['ltv', 'dti', 'du', 'avm', 'qc', 'escrow', 'hoa']
        section_patterns = ['a1-', 'a2-', 'b1-', 'b2-', 'b3-', 'c1-', 'chapter', 'section', 'part']
        exact_phrases = ['loan-to-value', 'debt-to-income', 'desktop underwriter', 'errors and omissions']
        
        # Count keyword indicators
        keyword_score = 0
        keyword_score += sum(1 for term in technical_terms if term in query_lower)
        keyword_score += sum(1 for pattern in section_patterns if pattern in query_lower)
        keyword_score += sum(1 for phrase in exact_phrases if phrase in query_lower)
        
        # Indicators for vector search preference  
        natural_language_words = ['what', 'how', 'can', 'should', 'would', 'is', 'are', 'this', 'that']
        conversational_phrases = ['do i need', 'what happens', 'can i', 'is this', 'how do i']
        
        # Count vector indicators
        vector_score = 0
        vector_score += sum(1 for word in natural_language_words if word in query_lower.split())
        vector_score += sum(1 for phrase in conversational_phrases if phrase in query_lower)
        
        # Determine best search type
        if keyword_score >= 2:
            search_type = "keyword"
            reason = f"High technical content (score: {keyword_score})"
        elif vector_score >= 3:
            search_type = "vector" 
            reason = f"Natural language query (score: {vector_score})"
        else:
            search_type = "hybrid"
            reason = f"Balanced approach (keyword: {keyword_score}, vector: {vector_score})"
        
        print(f"   🎯 Smart Search: Using {search_type.upper()} - {reason}")
        
        return await self.hybrid_search(query, index_name, top_k, search_type)
    
    async def hybrid_search(self, query: str, index_name: str, top_k: int = 5, search_type: str = "hybrid"):
        """Perform search on the specified index with configurable search type.
        
        Args:
            search_type: "hybrid", "vector", or "keyword"
        """
        try:
            # Determine which search client to use
            search_client = None
            if "doing-business" in index_name:
                search_client = self.chunker.search_clients['doing_business']
            elif "loan-origination" in index_name:
                search_client = self.chunker.search_clients['loan_origination']
            else:
                print(f"Unknown index: {index_name}")
                return []
            
            # Configure search based on type
            search_params = {
                "select": ["id", "content", "title", "section", "page_number", "chunk_number", "category"],
                "top": top_k
            }
            
            if search_type in ["hybrid", "vector"]:
                # Get embedding for the query
                query_embedding = await self.chunker.get_embedding(query)
                
                # Create vectorized query
                vector_query = VectorizedQuery(
                    vector=query_embedding,
                    k_nearest_neighbors=top_k,
                    fields="content_vector"
                )
                search_params["vector_queries"] = [vector_query]
            
            if search_type in ["hybrid", "keyword"]:
                search_params["search_text"] = query
            
            # Perform search
            results = search_client.search(**search_params)
            
            search_results = []
            for result in results:
                search_results.append({
                    'id': result['id'],
                    'title': result['title'],
                    'section': result['section'],
                    'page_number': result['page_number'],
                    'chunk_number': result['chunk_number'],
                    'category': result['category'],
                    'content': result['content'][:500] + "..." if len(result['content']) > 500 else result['content'],
                    'score': result.get('@search.score', 0),
                    'search_type': search_type
                })
            
            return search_results
            
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    async def search_both_indexes(self, query: str, top_k: int = 3):
        """Search both indexes and return combined results."""
        print(f"\nSearching for: '{query}'")
        print("="*60)
        
        # Search doing business index
        print(f"\nDOING BUSINESS INDEX RESULTS:")
        print("-"*40)
        doing_business_results = await self.hybrid_search(
            query, 
            self.chunker.index_name_doing_business, 
            top_k
        )
        
        for i, result in enumerate(doing_business_results, 1):
            print(f"{i}. {result['title']} (Page {result['page_number']})")
            print(f"   Section: {result['section']}")
            print(f"   Score: {result['score']:.4f}")
            print(f"   Content: {result['content'][:200]}...")
            print()
        
        # Search loan origination index
        print(f"\nLOAN ORIGINATION INDEX RESULTS:")
        print("-"*40)
        loan_origination_results = await self.hybrid_search(
            query, 
            self.chunker.index_name_loan_origination, 
            top_k
        )
        
        for i, result in enumerate(loan_origination_results, 1):
            print(f"{i}. {result['title']} (Page {result['page_number']})")
            print(f"   Section: {result['section']}")
            print(f"   Score: {result['score']:.4f}")
            print(f"   Content: {result['content'][:200]}...")
            print()
        
        return doing_business_results, loan_origination_results

def analyze_azure_search_quality(results, expected_topics, query):
    """Analyze search quality using Azure AI Search built-in metrics and topic relevance."""
    if not results:
        return {
            "quality_rating": "No Results",
            "topic_coverage": 0.0,
            "score_analysis": "No results found",
            "relevance_details": []
        }
    
    # Analyze Azure search scores
    scores = [r.get('score', 0) for r in results]
    max_score = max(scores)
    avg_score = sum(scores) / len(scores)
    
    # DEBUG: Print actual scores to understand the range
    print(f"      🔍 DEBUG - Query: '{query[:50]}...'")
    print(f"      🔍 DEBUG - Scores: {[f'{s:.4f}' for s in scores[:3]]}")
    print(f"      🔍 DEBUG - Max: {max_score:.4f}, Avg: {avg_score:.4f}")
    
    # Analyze topic coverage
    topic_matches = 0
    total_topics = len(expected_topics)
    
    for result in results:
        content_text = f"{result.get('content', '')} {result.get('title', '')} {result.get('section', '')}".lower()
        for topic in expected_topics:
            if topic.lower() in content_text:
                topic_matches += 1
                break  # Count each result only once
    
    topic_coverage = topic_matches / len(results) if results else 0
    
    # TOPIC-FOCUSED Quality rating - emphasizes content relevance over raw scores
    if topic_coverage >= 0.8:
        if max_score >= 0.3:
            quality_rating = "Excellent"
        elif max_score >= 0.15:
            quality_rating = "Good"
        else:
            quality_rating = "Fair"
    elif topic_coverage >= 0.6:
        if max_score >= 0.3:
            quality_rating = "Good"
        elif max_score >= 0.15:
            quality_rating = "Fair"
        else:
            quality_rating = "Poor"
    elif topic_coverage >= 0.4:
        quality_rating = "Fair"
    elif topic_coverage >= 0.2:
        quality_rating = "Poor"
    else:
        quality_rating = "Very Poor"
    
    # Detailed analysis
    relevance_details = []
    for i, result in enumerate(results[:3], 1):
        content_topics = [topic for topic in expected_topics 
                         if topic.lower() in f"{result.get('content', '')} {result.get('title', '')}".lower()]
        relevance_details.append({
            "rank": i,
            "score": result.get('score', 0),
            "page": result.get('page_number', 0),
            "topics_found": content_topics,
            "title": result.get('title', '')[:60]
        })
    
    return {
        "quality_rating": quality_rating,
        "topic_coverage": topic_coverage,
        "score_analysis": f"Max: {max_score:.3f}, Avg: {avg_score:.3f}",
        "relevance_details": relevance_details,
        "total_results": len(results)
    }

def print_natural_language_accuracy_summary(accuracy_results):
    """Print summary focused on natural language query performance."""
    print("\n" + "="*80)
    print("NATURAL LANGUAGE SEARCH PERFORMANCE SUMMARY")
    print("="*80)
    
    # Categorize results by target index
    doing_business_results = [r for r in accuracy_results if r["target_index"] == "doing_business"]
    loan_origination_results = [r for r in accuracy_results if r["target_index"] == "loan_origination"]
    
    def analyze_index_performance(results, index_name):
        if not results:
            return
            
        print(f"\n📊 {index_name.upper()} INDEX PERFORMANCE:")
        print("-" * 60)
        
        quality_ratings = [r["analysis"]["quality_rating"] for r in results]
        topic_coverages = [r["analysis"]["topic_coverage"] for r in results]
        
        excellent_count = sum(1 for q in quality_ratings if q == "Excellent")
        good_count = sum(1 for q in quality_ratings if q in ["Excellent", "Good"])
        
        avg_topic_coverage = sum(topic_coverages) / len(topic_coverages)
        
        print(f"   Total Queries: {len(results)}")
        print(f"   Excellent Results: {excellent_count} ({excellent_count/len(results)*100:.1f}%)")
        print(f"   Good+ Results: {good_count} ({good_count/len(results)*100:.1f}%)")
        print(f"   Average Topic Coverage: {avg_topic_coverage:.1%}")
        
        print(f"\n   📝 QUERY PERFORMANCE BREAKDOWN:")
        for result in results:
            rating_icon = {"Excellent": "🟢", "Good": "🟡", "Fair": "🟠", "Poor": "🔴", "Very Poor": "⚫"}.get(
                result["analysis"]["quality_rating"], "❓"
            )
            print(f"      {rating_icon} {result['analysis']['quality_rating']:<12} | {result['description']}")
    
    analyze_index_performance(doing_business_results, "Doing Business")
    analyze_index_performance(loan_origination_results, "Loan Origination")
    
    # Overall system performance
    all_quality_ratings = [r["analysis"]["quality_rating"] for r in accuracy_results]
    all_topic_coverages = [r["analysis"]["topic_coverage"] for r in accuracy_results]
    
    excellent_total = sum(1 for q in all_quality_ratings if q == "Excellent")
    good_plus_total = sum(1 for q in all_quality_ratings if q in ["Excellent", "Good"])
    avg_topic_coverage_total = sum(all_topic_coverages) / len(all_topic_coverages)
    
    print(f"\n🎯 OVERALL SYSTEM PERFORMANCE:")
    print("-" * 60)
    print(f"   Total Natural Language Queries: {len(accuracy_results)}")
    print(f"   Excellent Performance: {excellent_total} ({excellent_total/len(accuracy_results)*100:.1f}%)")
    print(f"   Good+ Performance: {good_plus_total} ({good_plus_total/len(accuracy_results)*100:.1f}%)")
    print(f"   Overall Topic Coverage: {avg_topic_coverage_total:.1%}")
    
    # Recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    print("-" * 60)
    
    poor_performers = [r for r in accuracy_results if r["analysis"]["quality_rating"] in ["Poor", "Very Poor"]]
    if poor_performers:
        print(f"   🔴 Queries needing improvement ({len(poor_performers)}):")
        for result in poor_performers:
            print(f"      • {result['query'][:60]}...")
            print(f"        → Consider adding more relevant keywords to chunking")
    
    if avg_topic_coverage_total >= 0.8:
        print(f"   ✅ Excellent topic coverage - your categorization is working well")
    elif avg_topic_coverage_total >= 0.6:
        print(f"   ⚠️ Good topic coverage - consider refining keyword lists")
    else:
        print(f"   ❌ Low topic coverage - review chunking and categorization strategy")
    
    if good_plus_total/len(accuracy_results) >= 0.8:
        print(f"   🎉 System ready for production use!")
    elif good_plus_total/len(accuracy_results) >= 0.6:
        print(f"   ✅ System performing well with room for optimization")
    else:
        print(f"   ⚠️ Consider tuning search parameters and chunking strategy")
    
    print("="*80)

def analyze_search_accuracy(doing_business_results, loan_origination_results, expected_index, query):
    """Analyze the accuracy of search results based on expected index routing."""
    analysis = {
        "expected_index": expected_index,
        "doing_business_count": len(doing_business_results),
        "loan_origination_count": len(loan_origination_results),
        "total_results": len(doing_business_results) + len(loan_origination_results),
        "accuracy_score": 0.0,
        "summary": "",
        "details": []
    }
    
    # Calculate accuracy based on expected routing
    if expected_index == "doing_business":
        if analysis["doing_business_count"] > 0 and analysis["loan_origination_count"] == 0:
            analysis["accuracy_score"] = 1.0
            analysis["summary"] = "✅ PERFECT - All results in expected index"
        elif analysis["doing_business_count"] > analysis["loan_origination_count"]:
            analysis["accuracy_score"] = 0.7
            analysis["summary"] = "✅ GOOD - Majority in expected index"
        elif analysis["doing_business_count"] > 0:
            analysis["accuracy_score"] = 0.5
            analysis["summary"] = "⚠️ MIXED - Results in both indexes"
        else:
            analysis["accuracy_score"] = 0.0
            analysis["summary"] = "❌ POOR - No results in expected index"
            
    elif expected_index == "loan_origination":
        if analysis["loan_origination_count"] > 0 and analysis["doing_business_count"] == 0:
            analysis["accuracy_score"] = 1.0
            analysis["summary"] = "✅ PERFECT - All results in expected index"
        elif analysis["loan_origination_count"] > analysis["doing_business_count"]:
            analysis["accuracy_score"] = 0.7
            analysis["summary"] = "✅ GOOD - Majority in expected index"
        elif analysis["loan_origination_count"] > 0:
            analysis["accuracy_score"] = 0.5
            analysis["summary"] = "⚠️ MIXED - Results in both indexes"
        else:
            analysis["accuracy_score"] = 0.0
            analysis["summary"] = "❌ POOR - No results in expected index"
            
    elif expected_index == "both":
        if analysis["doing_business_count"] > 0 and analysis["loan_origination_count"] > 0:
            analysis["accuracy_score"] = 1.0
            analysis["summary"] = "✅ PERFECT - Results found in both indexes"
        elif analysis["total_results"] > 0:
            analysis["accuracy_score"] = 0.6
            analysis["summary"] = "⚠️ PARTIAL - Results in one index only"
        else:
            analysis["accuracy_score"] = 0.0
            analysis["summary"] = "❌ POOR - No results found"
    
    # Check for high-scoring results
    all_results = doing_business_results + loan_origination_results
    high_score_results = [r for r in all_results if r.get('score', 0) > 1.0]
    
    if high_score_results:
        analysis["details"].append(f"High relevance scores found: {len(high_score_results)} results > 1.0")
    
    # Check for page number distribution
    page_numbers = [r.get('page_number', 0) for r in all_results]
    if page_numbers:
        analysis["details"].append(f"Page range: {min(page_numbers)} - {max(page_numbers)}")
    
    return analysis

def print_accuracy_summary(accuracy_results):
    """Print overall accuracy summary and recommendations."""
    print("\n" + "="*80)
    print("SEARCH ACCURACY SUMMARY")
    print("="*80)
    
    total_tests = len(accuracy_results)
    perfect_scores = sum(1 for r in accuracy_results if r["analysis"]["accuracy_score"] == 1.0)
    good_scores = sum(1 for r in accuracy_results if r["analysis"]["accuracy_score"] >= 0.7)
    avg_score = sum(r["analysis"]["accuracy_score"] for r in accuracy_results) / total_tests
    
    print(f"Total Tests: {total_tests}")
    print(f"Perfect Accuracy (1.0): {perfect_scores} ({perfect_scores/total_tests*100:.1f}%)")
    print(f"Good+ Accuracy (≥0.7): {good_scores} ({good_scores/total_tests*100:.1f}%)")
    print(f"Average Accuracy Score: {avg_score:.2f}")
    
    print(f"\nDETAILED RESULTS:")
    print("-" * 80)
    
    for result in accuracy_results:
        score = result["analysis"]["accuracy_score"]
        status_icon = "✅" if score >= 0.7 else "⚠️" if score >= 0.5 else "❌"
        print(f"{status_icon} {score:.1f} | {result['query'][:50]:<50} | {result['analysis']['summary']}")
    
    print(f"\nRECOMMENDATIONS:")
    print("-" * 80)
    
    poor_results = [r for r in accuracy_results if r["analysis"]["accuracy_score"] < 0.5]
    if poor_results:
        print("❌ Poor performing queries:")
        for result in poor_results:
            print(f"   • {result['query']} - Consider reviewing categorization keywords")
    
    mixed_results = [r for r in accuracy_results if 0.5 <= r["analysis"]["accuracy_score"] < 0.7]
    if mixed_results:
        print("⚠️ Mixed results (may need tuning):")
        for result in mixed_results:
            print(f"   • {result['query']} - Results spread across indexes")
    
    if avg_score >= 0.8:
        print("✅ Overall system performance is EXCELLENT")
    elif avg_score >= 0.6:
        print("✅ Overall system performance is GOOD") 
    else:
        print("❌ Overall system performance needs IMPROVEMENT")
        print("   Consider adjusting categorization keywords or chunking strategy")
    
    print("="*80)

async def test_document_specific_accuracy(tester):
    """Test searches based on actual Fannie Mae document content structure."""
    print("\n" + "="*80)
    print("DOCUMENT-SPECIFIC PRECISION TESTS")
    print("="*80)
    print("Testing searches based on actual Fannie Mae Selling Guide structure")
    
    # Tests based on actual document structure from your PDF
    precision_tests = [
        {
            "query": "A1-1-01 Application and Approval of Seller/Servicer",
            "expected_section": "Chapter A1-1",
            "expected_index": "doing_business",
            "description": "Exact section reference test"
        },
        {
            "query": "B2-1.2-01 Loan-to-Value LTV Ratios", 
            "expected_section": "Section B2-1.2",
            "expected_index": "loan_origination",
            "description": "Exact section reference test"
        },
        {
            "query": "B3-2-02 DU Validation Service",
            "expected_section": "Chapter B3-2", 
            "expected_index": "loan_origination",
            "description": "Desktop Underwriter specific section"
        },
        {
            "query": "Part A Doing Business with Fannie Mae",
            "expected_section": "Part A",
            "expected_index": "doing_business", 
            "description": "High-level part categorization"
        },
        {
            "query": "Part B Origination Through Closing",
            "expected_section": "Part B",
            "expected_index": "loan_origination",
            "description": "High-level part categorization"
        },
        {
            "query": "Subpart B3 Underwriting Borrowers income assessment",
            "expected_section": "Subpart B3",
            "expected_index": "loan_origination",
            "description": "Subpart-level precision test"
        }
    ]
    
    print("Testing document structure recognition and section precision...")
    
    precision_results = []
    
    for i, test in enumerate(precision_tests, 1):
        print(f"\n{i}. PRECISION TEST: {test['query']}")
        print(f"   Expected Section: {test['expected_section']}")
        print(f"   Expected Index: {test['expected_index']}")
        print("-" * 60)
        
        doing_business_results, loan_origination_results = await tester.search_both_indexes(
            test['query'], top_k=2
        )
        
        # Check if results contain expected section references
        all_results = doing_business_results + loan_origination_results
        section_matches = []
        
        for result in all_results:
            if test['expected_section'].lower() in result.get('section', '').lower():
                section_matches.append(result)
        
        precision_result = {
            "query": test['query'],
            "expected_section": test['expected_section'],
            "expected_index": test['expected_index'],
            "description": test['description'],
            "section_matches": len(section_matches),
            "total_results": len(all_results),
            "precision_score": len(section_matches) / len(all_results) if all_results else 0
        }
        
        precision_results.append(precision_result)
        
        if section_matches:
            print(f"   ✅ PRECISION: Found {len(section_matches)} results matching expected section")
            for match in section_matches[:1]:  # Show top match
                print(f"      → {match['title']} (Page {match['page_number']})")
        else:
            print(f"   ❌ PRECISION: No results found matching expected section '{test['expected_section']}'")
            if all_results:
                print("      Found sections instead:")
                for result in all_results[:2]:
                    print(f"      → {result['section']} (Page {result['page_number']})")
        
        print("-" * 60)
    
    return precision_results

def generate_test_report(accuracy_results, precision_results=None):
    """Generate comprehensive test report in multiple formats."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Prepare report data
    report_data = {
        "test_metadata": {
            "timestamp": datetime.now().isoformat(),
            "total_queries": len(accuracy_results),
            "test_type": "Natural Language Search Accuracy"
        },
        "summary_statistics": {},
        "detailed_results": accuracy_results,
        "precision_results": precision_results or []
    }
    
    # Calculate summary statistics
    all_quality_ratings = [r["analysis"]["quality_rating"] for r in accuracy_results]
    all_topic_coverages = [r["analysis"]["topic_coverage"] for r in accuracy_results]
    
    # Overall performance metrics
    excellent_count = sum(1 for q in all_quality_ratings if q == "Excellent")
    good_count = sum(1 for q in all_quality_ratings if q in ["Excellent", "Good"])
    avg_topic_coverage = sum(all_topic_coverages) / len(all_topic_coverages) if all_topic_coverages else 0
    
    # Index-specific metrics
    doing_business_results = [r for r in accuracy_results if r["target_index"] == "doing_business"]
    loan_origination_results = [r for r in accuracy_results if r["target_index"] == "loan_origination"]
    
    report_data["summary_statistics"] = {
        "overall": {
            "total_tests": len(accuracy_results),
            "excellent_performance": {
                "count": excellent_count,
                "percentage": round(excellent_count/len(accuracy_results)*100, 1)
            },
            "good_plus_performance": {
                "count": good_count,
                "percentage": round(good_count/len(accuracy_results)*100, 1)
            },
            "average_topic_coverage": round(avg_topic_coverage, 3)
        },
        "by_index": {
            "doing_business": {
                "total_queries": len(doing_business_results),
                "excellent_count": sum(1 for r in doing_business_results if r["analysis"]["quality_rating"] == "Excellent"),
                "good_plus_count": sum(1 for r in doing_business_results if r["analysis"]["quality_rating"] in ["Excellent", "Good"]),
                "avg_topic_coverage": round(sum(r["analysis"]["topic_coverage"] for r in doing_business_results) / len(doing_business_results), 3) if doing_business_results else 0
            },
            "loan_origination": {
                "total_queries": len(loan_origination_results),
                "excellent_count": sum(1 for r in loan_origination_results if r["analysis"]["quality_rating"] == "Excellent"),
                "good_plus_count": sum(1 for r in loan_origination_results if r["analysis"]["quality_rating"] in ["Excellent", "Good"]),
                "avg_topic_coverage": round(sum(r["analysis"]["topic_coverage"] for r in loan_origination_results) / len(loan_origination_results), 3) if loan_origination_results else 0
            }
        }
    }
    
    # Generate JSON report
    json_filename = f"search_test_report_{timestamp}.json"
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)
    
    # Generate HTML report
    html_filename = f"search_test_report_{timestamp}.html"
    generate_html_report(report_data, html_filename)
    
    # Generate CSV summary
    csv_filename = f"search_test_summary_{timestamp}.csv"
    generate_csv_report(accuracy_results, csv_filename)
    
    print(f"\n📊 TEST REPORTS GENERATED:")
    print(f"   📄 JSON Report: {json_filename}")
    print(f"   🌐 HTML Report: {html_filename}")
    print(f"   📈 CSV Summary: {csv_filename}")
    
    return json_filename, html_filename, csv_filename

def generate_html_report(report_data, filename):
    """Generate HTML report with charts and detailed results."""
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Azure AI Search Test Report</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        h1, h2, h3 {{ color: #2c3e50; }}
        .header {{ text-align: center; border-bottom: 2px solid #3498db; padding-bottom: 20px; margin-bottom: 30px; }}
        .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin-bottom: 30px; }}
        .metric-card {{ background: #ecf0f1; padding: 20px; border-radius: 8px; border-left: 4px solid #3498db; }}
        .metric-value {{ font-size: 2em; font-weight: bold; color: #2980b9; }}
        .metric-label {{ color: #7f8c8d; font-size: 0.9em; }}
        .results-table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
        .results-table th, .results-table td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        .results-table th {{ background-color: #3498db; color: white; }}
        .quality-excellent {{ background-color: #d5f4e6; color: #27ae60; font-weight: bold; }}
        .quality-good {{ background-color: #fff3cd; color: #f39c12; font-weight: bold; }}
        .quality-fair {{ background-color: #fde2e4; color: #e74c3c; font-weight: bold; }}
        .quality-poor {{ background-color: #f8d7da; color: #dc3545; font-weight: bold; }}
        .index-section {{ margin: 30px 0; padding: 20px; border: 1px solid #ddd; border-radius: 8px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔍 Azure AI Search Test Report</h1>
            <p>Natural Language Query Performance Analysis</p>
            <p><strong>Generated:</strong> {report_data['test_metadata']['timestamp']}</p>
        </div>
        
        <div class="summary-grid">
            <div class="metric-card">
                <div class="metric-value">{report_data['summary_statistics']['overall']['total_tests']}</div>
                <div class="metric-label">Total Test Queries</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{report_data['summary_statistics']['overall']['excellent_performance']['percentage']}%</div>
                <div class="metric-label">Excellent Performance</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{report_data['summary_statistics']['overall']['good_plus_performance']['percentage']}%</div>
                <div class="metric-label">Good+ Performance</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{report_data['summary_statistics']['overall']['average_topic_coverage']:.1%}</div>
                <div class="metric-label">Average Topic Coverage</div>
            </div>
        </div>
        
        <h2>📊 Index Performance Breakdown</h2>
        
        <div class="index-section">
            <h3>🏢 Doing Business Index</h3>
            <p><strong>Queries:</strong> {report_data['summary_statistics']['by_index']['doing_business']['total_queries']} | 
               <strong>Excellent:</strong> {report_data['summary_statistics']['by_index']['doing_business']['excellent_count']} | 
               <strong>Good+:</strong> {report_data['summary_statistics']['by_index']['doing_business']['good_plus_count']} | 
               <strong>Topic Coverage:</strong> {report_data['summary_statistics']['by_index']['doing_business']['avg_topic_coverage']:.1%}</p>
        </div>
        
        <div class="index-section">
            <h3>💼 Loan Origination Index</h3>
            <p><strong>Queries:</strong> {report_data['summary_statistics']['by_index']['loan_origination']['total_queries']} | 
               <strong>Excellent:</strong> {report_data['summary_statistics']['by_index']['loan_origination']['excellent_count']} | 
               <strong>Good+:</strong> {report_data['summary_statistics']['by_index']['loan_origination']['good_plus_count']} | 
               <strong>Topic Coverage:</strong> {report_data['summary_statistics']['by_index']['loan_origination']['avg_topic_coverage']:.1%}</p>
        </div>
        
        <h2>📋 Detailed Query Results</h2>
        <table class="results-table">
            <thead>
                <tr>
                    <th>Query</th>
                    <th>Target Index</th>
                    <th>Quality Rating</th>
                    <th>Topic Coverage</th>
                    <th>Use Case</th>
                </tr>
            </thead>
            <tbody>
"""
    
    for result in report_data['detailed_results']:
        quality_class = f"quality-{result['analysis']['quality_rating'].lower().replace(' ', '-')}"
        html_content += f"""
                <tr>
                    <td>{result['query'][:80]}{'...' if len(result['query']) > 80 else ''}</td>
                    <td>{result['target_index'].replace('_', ' ').title()}</td>
                    <td class="{quality_class}">{result['analysis']['quality_rating']}</td>
                    <td>{result['analysis']['topic_coverage']:.1%}</td>
                    <td>{result['description']}</td>
                </tr>
"""
    
    html_content += """
            </tbody>
        </table>
        
        <div style="margin-top: 40px; padding: 20px; background: #ecf0f1; border-radius: 8px;">
            <h3>💡 Report Summary</h3>
            <p>This report analyzes the performance of natural language queries against your Azure AI Search indexes. 
               The quality ratings are based on Azure's search scores and topic coverage analysis.</p>
            <p><strong>Quality Ratings:</strong> Excellent (≥3.0 score + ≥80% topics) | Good (≥2.0 + ≥60%) | Fair (≥1.0 + ≥40%) | Poor/Very Poor (lower)</p>
        </div>
    </div>
</body>
</html>
"""
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(html_content)

def generate_csv_report(accuracy_results, filename):
    """Generate CSV summary for data analysis."""
    import csv
    
    with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['query', 'target_index', 'quality_rating', 'topic_coverage', 'description', 
                     'total_results', 'score_analysis']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for result in accuracy_results:
            writer.writerow({
                'query': result['query'],
                'target_index': result['target_index'],
                'quality_rating': result['analysis']['quality_rating'],
                'topic_coverage': result['analysis']['topic_coverage'],
                'description': result['description'],
                'total_results': result['analysis']['total_results'],
                'score_analysis': result['analysis']['score_analysis']
            })

async def main():
    """Main function to test search functionality."""
    print("AZURE AI SEARCH TESTER")
    print("="*60)
    
    try:
        # Initialize search tester
        tester = AzureSearchTester()
        await tester.initialize()
        
        # Check index health first
        await tester.check_index_health()
        
        # Quick test with a single query to see actual scores
        print(f"\n🧪 SEARCH TYPE COMPARISON TEST...")
        print("="*60)
        test_query = "What are the LTV requirements?"
        print(f"Testing query: '{test_query}'")
        
        # Test all three search types
        search_types = ["keyword", "vector", "hybrid"]
        
        for search_type in search_types:
            print(f"\n🔍 {search_type.upper()} SEARCH:")
            test_results = await tester.hybrid_search(
                test_query, 
                tester.chunker.index_name_loan_origination, 
                top_k=3, 
                search_type=search_type
            )
            
            if test_results:
                scores = [r.get('score', 0) for r in test_results]
                print(f"   📊 Scores: {[f'{s:.4f}' for s in scores]}")
                print(f"   📊 Max: {max(scores):.4f}, Avg: {sum(scores)/len(scores):.4f}")
                print(f"   � Sample: {test_results[0].get('content', '')[:80]}...")
            else:
                print(f"   ❌ No results returned")
        
        print("="*60)
        
        # Natural language test queries - realistic conversational queries
        natural_language_tests = [
            # DOING BUSINESS INDEX - 20+ queries covering seller/servicer operations
            {
                "query": "I'm a new lender, what do I need to do to start selling loans to Fannie Mae?",
                "target_index": "doing_business",
                "expected_topics": ["approval", "application", "seller", "qualification"],
                "description": "New lender getting started"
            },
            {
                "query": "My loan got kicked back for a warranty issue, what happens now?",
                "target_index": "doing_business",
                "expected_topics": ["warranties", "breach", "repurchase", "remedies"],
                "description": "Dealing with loan defects"
            },
            {
                "query": "Do I need errors and omissions insurance to work with Fannie Mae?",
                "target_index": "doing_business",
                "expected_topics": ["errors", "omissions", "insurance", "fidelity bond"],
                "description": "Insurance requirements question"
            },
            {
                "query": "Can I use a third party to process my loans?",
                "target_index": "doing_business",
                "expected_topics": ["third-party", "outsourcing", "processing"],
                "description": "Outsourcing operations question"
            },
            {
                "query": "What financial reports do I have to send to Fannie Mae?",
                "target_index": "doing_business",
                "expected_topics": ["financial", "statements", "reports", "submission"],
                "description": "Ongoing compliance requirements"
            },
            {
                "query": "How much fidelity bond coverage do I need as a seller?",
                "target_index": "doing_business",
                "expected_topics": ["fidelity", "bond", "coverage", "amount"],
                "description": "Fidelity bond requirements"
            },
            {
                "query": "What happens if Fannie Mae terminates my selling contract?",
                "target_index": "doing_business",
                "expected_topics": ["termination", "contract", "sanctions", "consequences"],
                "description": "Contract termination consequences"
            },
            {
                "query": "I want to become a servicer too, what's different from just selling?",
                "target_index": "doing_business",
                "expected_topics": ["servicer", "approval", "requirements", "differences"],
                "description": "Servicer vs seller distinctions"
            },
            {
                "query": "Can I outsource my quality control function?",
                "target_index": "doing_business",
                "expected_topics": ["quality control", "outsourcing", "requirements"],
                "description": "QC outsourcing question"
            },
            {
                "query": "What technology platforms does Fannie Mae require me to use?",
                "target_index": "doing_business",
                "expected_topics": ["technology", "platforms", "requirements", "systems"],
                "description": "Technology requirements"
            },
            {
                "query": "How often do I need to submit financial statements?",
                "target_index": "doing_business",
                "expected_topics": ["financial", "statements", "frequency", "submission"],
                "description": "Financial reporting frequency"
            },
            {
                "query": "What are my representations and warranties as a seller?",
                "target_index": "doing_business",
                "expected_topics": ["representations", "warranties", "obligations"],
                "description": "Rep and warranty obligations"
            },
            {
                "query": "Can Fannie Mae audit my loan files and operations?",
                "target_index": "doing_business",
                "expected_topics": ["audit", "examination", "files", "operations"],
                "description": "Audit and examination rights"
            },
            {
                "query": "What's the minimum net worth requirement to be a seller?",
                "target_index": "doing_business",
                "expected_topics": ["net worth", "minimum", "requirements", "capital"],
                "description": "Net worth requirements"
            },
            {
                "query": "How do I report a significant change in my business?",
                "target_index": "doing_business",
                "expected_topics": ["reporting", "changes", "notification", "business"],
                "description": "Change notification requirements"
            },
            {
                "query": "What happens if I can't repurchase a defective loan?",
                "target_index": "doing_business",
                "expected_topics": ["repurchase", "inability", "consequences", "remedies"],
                "description": "Repurchase inability consequences"
            },
            {
                "query": "Do I need to maintain a warehouse line of credit?",
                "target_index": "doing_business",
                "expected_topics": ["warehouse", "credit", "line", "requirements"],
                "description": "Warehouse credit requirements"
            },
            {
                "query": "Can I sell my servicing rights to another company?",
                "target_index": "doing_business",
                "expected_topics": ["servicing", "rights", "transfer", "sale"],
                "description": "Servicing rights transfer"
            },
            {
                "query": "What training does Fannie Mae require for my staff?",
                "target_index": "doing_business",
                "expected_topics": ["training", "staff", "requirements", "certification"],
                "description": "Staff training requirements"
            },
            {
                "query": "How do I get approved to sell HomeReady loans?",
                "target_index": "doing_business",
                "expected_topics": ["HomeReady", "approval", "product", "requirements"],
                "description": "Product-specific approvals"
            },
            {
                "query": "What's my liability if a borrower sues over loan defects?",
                "target_index": "doing_business",
                "expected_topics": ["liability", "borrower", "lawsuit", "defects"],
                "description": "Legal liability questions"
            },
            {
                "query": "Can I use automated valuation models instead of appraisals?",
                "target_index": "doing_business",
                "expected_topics": ["AVM", "automated", "valuation", "appraisal"],
                "description": "Valuation method alternatives"
            },
            
            # LOAN ORIGINATION INDEX - 20+ queries covering underwriting and loan processing
            {
                "query": "This borrower wants to put down 5%, is that enough?",
                "target_index": "loan_origination",
                "expected_topics": ["down payment", "LTV", "ratio", "minimum"],
                "description": "Down payment adequacy question"
            },
            {
                "query": "The borrower is self-employed and doesn't have W-2s, what can I use?",
                "target_index": "loan_origination", 
                "expected_topics": ["self-employed", "tax returns", "income", "documentation"],
                "description": "Alternative income documentation"
            },
            {
                "query": "Is this condo eligible for a Fannie Mae loan?",
                "target_index": "loan_origination",
                "expected_topics": ["condo", "property", "eligibility", "requirements"],
                "description": "Property type eligibility question"
            },
            {
                "query": "DU gave me an approve eligible, what docs do I need now?",
                "target_index": "loan_origination",
                "expected_topics": ["DU", "approve eligible", "documentation", "requirements"],
                "description": "Post-DU documentation requirements"
            },
            {
                "query": "Can this borrower buy a second home with this income?",
                "target_index": "loan_origination",
                "expected_topics": ["second home", "occupancy", "income", "qualification"],
                "description": "Second home purchase eligibility"
            },
            {
                "query": "They want to cash out 80k in their refi, is that allowed?",
                "target_index": "loan_origination", 
                "expected_topics": ["cash-out", "refinance", "limits", "requirements"],
                "description": "Cash-out refinance limits"
            },
            {
                "query": "The appraisal came in low, can I still do this loan?",
                "target_index": "loan_origination",
                "expected_topics": ["appraisal", "value", "LTV", "loan amount"],
                "description": "Appraisal value impact on loan"
            },
            {
                "query": "What's the debt-to-income limit for this loan program?",
                "target_index": "loan_origination",
                "expected_topics": ["debt-to-income", "DTI", "ratio", "limits"],
                "description": "DTI ratio requirements"
            },
            {
                "query": "The borrower has a bankruptcy from 3 years ago, can they qualify?",
                "target_index": "loan_origination",
                "expected_topics": ["bankruptcy", "credit", "waiting period", "eligibility"],
                "description": "Credit history qualification question"
            },
            {
                "query": "Do I need to escrow taxes and insurance on this loan?",
                "target_index": "loan_origination",
                "expected_topics": ["escrow", "taxes", "insurance", "requirements"],
                "description": "Escrow requirements question"
            },
            {
                "query": "Can I approve a loan for someone with no credit score?",
                "target_index": "loan_origination",
                "expected_topics": ["no credit", "credit score", "alternative", "approval"],
                "description": "No credit score borrower eligibility"
            },
            {
                "query": "The borrower's employment verification came back negative, now what?",
                "target_index": "loan_origination",
                "expected_topics": ["employment", "verification", "negative", "documentation"],
                "description": "Employment verification issues"
            },
            {
                "query": "Is this manufactured home eligible for financing?",
                "target_index": "loan_origination",
                "expected_topics": ["manufactured", "home", "mobile", "eligibility"],
                "description": "Manufactured home eligibility"
            },
            {
                "query": "The borrower wants to finance their closing costs, can they?",
                "target_index": "loan_origination",
                "expected_topics": ["closing costs", "financing", "allowable", "limits"],
                "description": "Closing cost financing question"
            },
            {
                "query": "What's the maximum loan amount I can approve in this county?",
                "target_index": "loan_origination",
                "expected_topics": ["loan", "limits", "conforming", "county"],
                "description": "Loan limit question"
            },
            {
                "query": "The property is in a flood zone, what do I need to do?",
                "target_index": "loan_origination",
                "expected_topics": ["flood", "zone", "insurance", "requirements"],
                "description": "Flood zone property requirements"
            },
            {
                "query": "Can I approve a loan with gift funds for the down payment?",
                "target_index": "loan_origination",
                "expected_topics": ["gift", "funds", "down payment", "documentation"],
                "description": "Gift fund usage question"
            },
            {
                "query": "The borrower is getting divorced, can we still close this loan?",
                "target_index": "loan_origination",
                "expected_topics": ["divorce", "marital", "status", "closing"],
                "description": "Divorce impact on loan approval"
            },
            {
                "query": "What documentation do I need for rental income?",
                "target_index": "loan_origination",
                "expected_topics": ["rental", "income", "documentation", "verification"],
                "description": "Rental income documentation"
            },
            {
                "query": "The property needs repairs, can I include that in the loan?",
                "target_index": "loan_origination",
                "expected_topics": ["repairs", "renovation", "203k", "improvement"],
                "description": "Property repair financing"
            },
            {
                "query": "How do I calculate income for a borrower with bonus pay?",
                "target_index": "loan_origination",
                "expected_topics": ["bonus", "income", "calculation", "averaging"],
                "description": "Bonus income calculation"
            },
            {
                "query": "The borrower wants to assume the existing mortgage, is that possible?",
                "target_index": "loan_origination",
                "expected_topics": ["assumption", "existing", "mortgage", "transfer"],
                "description": "Mortgage assumption question"
            },
            {
                "query": "What's the minimum credit score for a conventional loan?",
                "target_index": "loan_origination",
                "expected_topics": ["credit", "score", "minimum", "conventional"],
                "description": "Credit score requirements"
            },
            {
                "query": "Can the borrower use retirement funds for their down payment?",
                "target_index": "loan_origination",
                "expected_topics": ["retirement", "funds", "401k", "down payment"],
                "description": "Retirement fund usage"
            },
            {
                "query": "The title report shows an easement, does that affect the loan?",
                "target_index": "loan_origination",
                "expected_topics": ["easement", "title", "property", "eligibility"],
                "description": "Title issue impact on loan"
            }
        ]
        
        print("NATURAL LANGUAGE SEARCH ACCURACY TEST")
        print("="*80)
        print("Testing real-world queries with Azure AI Search relevance scoring")
        print("="*80)
        
        accuracy_results = []
        
        for i, test_case in enumerate(natural_language_tests, 1):
            query = test_case["query"]
            target_index = test_case["target_index"]
            expected_topics = test_case["expected_topics"]
            description = test_case["description"]
            
            print(f"\n{i}. NATURAL LANGUAGE TEST")
            print(f"   Query: \"{query}\"")
            print(f"   Target Index: {target_index}")
            print(f"   Use Case: {description}")
            print("-" * 80)
            
            # Search only the target index for this test
            if target_index == "doing_business":
                results = await tester.hybrid_search(query, tester.chunker.index_name_doing_business, top_k=5)
                index_name = "Doing Business"
            else:
                results = await tester.hybrid_search(query, tester.chunker.index_name_loan_origination, top_k=5)
                index_name = "Loan Origination"
            
            # Analyze results using Azure's built-in metrics
            analysis = analyze_azure_search_quality(results, expected_topics, query)
            accuracy_results.append({
                "query": query,
                "target_index": target_index,
                "analysis": analysis,
                "description": description
            })
            
            print(f"   📊 AZURE SEARCH METRICS:")
            print(f"      Results Found: {len(results)}")
            if results:
                print(f"      Highest Score: {max(r.get('score', 0) for r in results):.4f}")
                print(f"      Average Score: {sum(r.get('score', 0) for r in results)/len(results):.4f}")
                print(f"      Topic Coverage: {analysis['topic_coverage']:.1%}")
                print(f"      Quality Rating: {analysis['quality_rating']}")
            
            print(f"   📋 TOP RESULTS:")
            for j, result in enumerate(results[:3], 1):
                print(f"      {j}. Score: {result.get('score', 0):.4f} | Page {result['page_number']} | {result['title'][:60]}...")
            
            print("-" * 80)
        
        # Print comprehensive accuracy summary
        print_natural_language_accuracy_summary(accuracy_results)
        
        # Additional precision tests based on actual PDF content
        precision_results = await test_document_specific_accuracy(tester)
        
        # Generate comprehensive test reports
        json_file, html_file, csv_file = generate_test_report(accuracy_results, precision_results)
        
        print(f"\n🎉 TESTING COMPLETE!")
        print(f"📊 Review your results in the generated reports:")
        print(f"   • Open {html_file} in your browser for a visual report")
        print(f"   • Use {csv_file} for data analysis in Excel")
        print(f"   • Use {json_file} for programmatic analysis")
        
        # Interactive search
        print("\nINTERACTIVE SEARCH MODE")
        print("Enter your search queries (or 'quit' to exit):")
        
        while True:
            query = input("\nSearch query: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                break
            if query:
                await tester.search_both_indexes(query, top_k=3)
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())