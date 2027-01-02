#include <iostream>
#include "HNSW.h"
#include <eigen3/Eigen/Dense>
#include <cmath>
#include <string>
#include <fstream>

HNSW::HNSW *  RandomHNSW(int dim,int N){
    HNSW::HNSW *Structure=new HNSW::HNSW();
    Eigen::MatrixXf Vectors(dim,1);
    Vectors.col(static_cast<Eigen::Index>(0))=Eigen::VectorXf::Zero(dim);
    Structure->vectors=Vectors;
    Structure->Mmax=20;
    Structure->Entry=nullptr;
    std::vector<struct HNSW::Node *>Nodes;
    Structure->Nodes=Nodes;
    Structure->MaxLayer=-1;
    float normalisation=((float)(1.0))/((float)std::log((double)Structure->Mmax));
    for(int i=0;i<N;i+=1){
        Eigen::VectorXf V=Eigen::VectorXf::Random(dim);
        HNSW::insert(Structure,V,40,normalisation);
    }
    return Structure;
}

std::vector<double> Recall(int K,int searchK){
    std::vector<double> ans;
    for(int dim=2;dim<=128;dim*=4){
        HNSW::HNSW *DB0=RandomHNSW(dim,1000);
        float r1=0;
        for(int i=0;i<200;i+=1){
            Eigen::VectorXf V=Eigen::VectorXf::Random(dim);
            std::vector<std::pair<float,int>> distances;
            for(int j=1;j<=DB0->Nodes.size();j+=1){
                distances.push_back(
                    {
                        (DB0->vectors.col(j)-V).norm(),j
                    }
                );
            }
            std::sort(distances.begin(),distances.end());
            std::set<std::pair<float,struct HNSW::Node*>> Search= HNSW::KNN(DB0,V,10,searchK);
            auto it=Search.begin();
            int correct=1;
            for(int i=0;i<10;i+=1){
                if(distances[i].second!=it->second->index){
                    correct=0;
                    break;
                }
                it++;
            }
            r1+=(correct);
        }
        ans.push_back(r1/200);
    }
    return ans;
}

int main(int argc,char *argv[]){
    if(argc>1){
        try {
            if(argc<4){
                std::cout<<"Usage: ./build/DB hi lo step";
                return 0;
            }
            int hi=std::stof(argv[1]);
            int lo=std::stof(argv[2]);
            int step=std::stof(argv[3]);
            int K=lo;
            while(lo<hi){
                std::vector<double> r=Recall(K,lo);
                int index=0;
                std::cout<<"Searchk= "<<lo<<"\n";
                for(int i=2;i<=128;i*=4){
                    std::cout<<std::fixed<<std::setprecision(7)<<"dim= "<<i<<" recall: "<<r[index]<<"\n";
                    index+=1;
                }
                std::cout<<"\n\n";
                lo+=step;
            }

        }
         catch (const std::invalid_argument& e) {
            std::cerr << "Error: Inputs must be valid numbers.\n";
            return 1;
        } 
        catch (const std::out_of_range& e) {
            std::cerr << "Error: Number is out of float range.\n";
            return 1;
        }
    }
    else{
        int hi=50;
        int lo=0;
        int step=10;
        int K=10;
        while(lo<hi){
            std::vector<double> r=Recall(K,lo);
            int index=0;
            std::cout<<"Searchk= "<<lo<<"\n";
            for(int i=2;i<=128;i*=4){
                std::cout<<std::fixed<<std::setprecision(7)<<"dim= "<<i<<" recall: "<<r[index]<<"\n";
                index+=1;
            }
            std::cout<<"\n\n";
            lo+=step;
        }
    }
}