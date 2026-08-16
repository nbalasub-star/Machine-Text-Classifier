#include "csvstream.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <cassert>
#include <string>
#include <vector>
#include <map>
#include <regex>
#include <exception>
#include <cmath>
#include <set>


using namespace std;

class Classifier{
    public:

    Classifier(): totalposts(0){}

    void trainwithclassifier(csvstream& csv){
        map <string,string> rowpost;
        while (csv>>rowpost){
            string post=rowpost["content"];
            string label=rowpost["tag"];
            ++totalposts;
            postsbylabel[label]+=1;

            set<string>uniquewords;
            istringstream iss(post);
            string newword;
            while (iss>>newword){
                uniquewords.insert(newword);
            }

            for (const auto& w:uniquewords){
                postsbyword[w]+=1;
                postsperlabelword[label][w]+=1;
                vocab.insert(w);

            }
        }
        }

        void printtrainclassifier(csvstream& csv){
            map<string,string> rows;
            while (csv>>rows){
                 cout << "  label = " <<rows["tag"]<<
                 ", content = " << rows["content"] << "\n";

            }
        }

    

    double scoring(const string& post, const string& label) const{
        double logprobability=
        log(static_cast<double>(postsbylabel.at(label))/totalposts);
        set<string> words;
        string w;
        istringstream iss(post);

        while (iss>>w){
            words.insert(w);
            //count that each word is counted once and added to words
        }

        for (const string&w: words){
            int countlabelw=0;
            auto finalLabel=postsperlabelword.find(label);
            if (finalLabel != postsperlabelword.end()){
                auto finalword=finalLabel->second.find(w);
                if (finalword != finalLabel->second.end()){
                    countlabelw=finalword->second;
                }

            }

            if (countlabelw>0){
                double probability=static_cast<double>(countlabelw)/
                postsbylabel.at(label);
                logprobability+=log(probability);
            }

            else if (postsbyword.count(w)>0){
                double probability=static_cast<double>(postsbyword.at(w))
                /totalposts;
                logprobability+=log(probability);
            }

            else{
                double probability=1.0/totalposts;
                logprobability+=log(probability);
            }

        }
        return logprobability;
    }

    string prediction(const string& post) const{
        auto potentiallabel=postsbylabel.begin();

        string bestlabel=potentiallabel->first;
        double bestscore=scoring(post,bestlabel);
        ++potentiallabel;

        while (potentiallabel != postsbylabel.end()){
            double currentscore=scoring(post,potentiallabel->first);

            if (currentscore>bestscore){
                bestscore=currentscore;
                bestlabel=potentiallabel->first;
            }

            ++potentiallabel;

        }
        return bestlabel;
    }

    int getTotalPosts() const{
        return totalposts;

    }

    map <string, int> getpostsbylabel() const{
        return postsbylabel;

    }
    
    map <string,  map <string, int>> getpostsperlabelword() const{
        return postsperlabelword;
    }

    int vocab_size() const{
        return vocab.size();
    }


    private:

    int totalposts;
    set <string> vocab;
    map <string, int> postsbyword;
    map <string, int> postsbylabel;
    map <string,  map <string, int>> postsperlabelword;


};

void print_training_output(const Classifier& classfi){
    cout << "classes:\n" ;

    for (const auto& pair:classfi.getpostsbylabel()){
        const string& newlabel=pair.first;
        int countv=pair.second;

        double logprior=log(static_cast<double>(countv)/
        classfi.getTotalPosts());

        cout.precision(3);

        cout << "  " << newlabel << ", " << countv
        << " examples, log-prior = " <<logprior << "\n";

    }

    cout << "classifier parameters:\n";

    for (const auto& cpair : classfi.getpostsperlabelword()){
        const string& label=cpair.first;

        for (const auto& wpair : cpair.second){
            const string& word=wpair.first;
            int count=wpair.second;

            double loglikelihood= log(static_cast<double>(count)/
            classfi.getpostsbylabel().at(label));

            cout << "  "<< label <<":"<<word<<", count = "<<count<<
            ", log-likelihood = "<< loglikelihood <<"\n";

        }

    }
}

int main(int argc, char **argv) {
    if (argc<2||argc>3){
        cout << "Usage: classifier.exe TRAIN_FILE [TEST_FILE]" << endl;
        return 1;
    }

    csvstream csvtraining(argv[1]);

    Classifier classi;
    
    classi.trainwithclassifier(csvtraining);
    
    if (argc==2){
        cout<<"training data:\n";

        csvstream csvtraining2(argv[1]);

        classi.printtrainclassifier(csvtraining2);
        
        cout<<"trained on "<<classi.getTotalPosts() << " examples\n";
        cout <<"vocabulary size = " <<classi.vocab_size()<<"\n\n";

        print_training_output(classi);

        return 0;
    }

    csvstream csvtest(argv[2]);

        cout<<"trained on "<<classi.getTotalPosts() << " examples\n";

        cout<<"\ntest data:\n";

        cout.precision(3);

        map<string,string> row;

        int correct=0;
        int test=0;
        while (csvtest >>row){
            string content=row["content"];
            string correctlabel=row["tag"];

            string predict=classi.prediction(content);
            double score=classi.scoring(content,predict);

        

            cout << "  correct = " << correctlabel << ", predicted = " 
            << predict << ", log-probability score = " <<score<<"\n";
            cout<<"  content = " <<content<<"\n\n";

            if (predict==correctlabel){
                correct+=1;
            }
            test+=1;
        }
        cout <<"performance: " << correct<<" / " <<test
        <<" posts predicted correctly\n";

        return 0;
    }

         
    
