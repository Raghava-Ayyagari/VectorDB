#include <iostream>
#include "HNSW.h"
#include <eigen3/Eigen/Dense>
#include <cmath>
#include <string>
#include <fstream>

void  RandomHNSW(std::string Name,int dim,int N){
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
    Structure->save(Name);
}

//5 clusters one at origin,one at (clusterdistance,0),(-clusterdistance,0),(0,clusterdistance),(0,-clusterdistance)
void clusterHNSW(std::string Name,int nPerCluster,float clusterdistance,float noise){
    HNSW::HNSW *Structure=new HNSW::HNSW();
    Eigen::MatrixXf Vectors(2,1);
    Vectors.col(static_cast<Eigen::Index>(0))=Eigen::VectorXf::Zero(2);
    Structure->vectors=Vectors;
    Structure->Mmax=20;
    Structure->Entry=nullptr;
    std::vector<struct HNSW::Node *>Nodes;
    Structure->Nodes=Nodes;
    Structure->MaxLayer=-1;
    float normalisation=((float)(1.0))/((float)std::log((double)Structure->Mmax));
    for(int i=0;i<nPerCluster;i+=1){
        Eigen::VectorXf V=Eigen::VectorXf::Random(2);
        V[0]*=noise;
        V[1]*=noise;
        HNSW::insert(Structure,V,40,normalisation);
        V[0]+=clusterdistance;
        HNSW::insert(Structure,V,40,normalisation);
        V[0]-=2*clusterdistance;
        HNSW::insert(Structure,V,40,normalisation);
        V[0]+=clusterdistance;
        V[1]+=clusterdistance;
        HNSW::insert(Structure,V,40,normalisation);
        V[1]-=2*clusterdistance;
        HNSW::insert(Structure,V,40,normalisation);
    }
    Structure->save(Name);
}

int main(int argc,char *argv[]){
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0] << "<n per Cluster> <Cluster distance> <construction noise factor>  <test noise >  <K> <print T or F>\n";
        return 1;
    }

    try {
        int nperC=std::stof(argv[1]);
        float cd = std::stof(argv[2]);
        float noise = std::stof(argv[3]);
        int K=std::stof(argv[5]);
        float testnoise=std::stof(argv[4]);
        //std::cout<<"cluster distance: "<<cd<<"  noise: "<<noise<<"\n";
        if(argc==7&&std::string(argv[6])=="T"){
            std::cout<<"cluster distance: "<<cd<<"  constructionnoise: "<<noise<<" search for "<<K<<" neighbours with testing noise of "<<testnoise<<"\n";
        }
        clusterHNSW("./Store/ClusterHNSW.bin",nperC,cd,noise);
        
        HNSW::HNSW *Structure=new HNSW::HNSW();
        Structure->load("./Store/ClusterHNSW.bin");

        if(argc==7&&std::string(argv[6])=="T"){
            std::cout<<"Porceeding to random queries from a DB of size "<<Structure->Nodes.size()<<"\n";
            std::cout<<"Confidence of clusters 1-K\n";
        }
        float corrects=0;
        float conifdence=0;
        for(int i=0;i<1000;i+=1){
            Eigen::VectorXf V=Eigen::VectorXf::Random(2);
            V[0]*=testnoise;
            V[1]*=testnoise;
            std::random_device rd;
            std::mt19937 gen(rd());

            // 2. Define the inclusive range [1, K]
            std::uniform_int_distribution<> distrib(1, 5);

            // 3. Generate the random number
            int random_num = distrib(gen);
            switch (random_num)
            {
            case 5:
                V[1]-=cd;
                break;
            
            case 4:
                V[1]+=cd;
            default:
                break;
            }

            switch (random_num)
            {
            case 3:
                V[0]-=cd;
                break;
            
            case 2:
                V[0]+=cd;
            default:
                break;
            }
            std::set<std::pair<float,struct HNSW::Node *>> kNearestNeigbours=HNSW::KNN(Structure,V,K);
            std::vector<int> freq(5,0);
            std::vector<float>softmax(5,0.0);
            float totalsum=0.0;
            for(auto it=kNearestNeigbours.begin();it!=kNearestNeigbours.end();it++){
                freq[((*it).second->index)%5]+=1;
            }
            for(int j=0;j<5;j+=1){
                float val=std::expf((float)freq[j]);
                totalsum+=val;
                softmax[j]=val;
            }
            int maxindex=0;
            float val=0.0;
            for(int j=1;j<=5;j+=1){
                softmax[j%5]=softmax[j%5]/totalsum;
                if(softmax[j%5]>val){
                    maxindex=j;
                    val=softmax[j%5];
                }
                if(argc==7&&std::string(argv[6])=="T"&&i%100==0){
                    std::cout<<std::fixed<<std::setprecision(7)<<softmax[j%5]<<" ";
                }   
            }
            corrects+=(random_num==maxindex);
            conifdence+=softmax[maxindex%5];
            if(argc==7&&std::string(argv[6])=="T"&&i%100==0){
                std::cout<<"\nActual: "<<random_num<<"    Predicted by KNN: "<<maxindex<<" with confidence of "<<softmax[maxindex%5]<<((random_num==maxindex)?("  Correct\n\n"):("   Wrong\n\n"));
            }
        }
        if(argc==7&&std::string(argv[6])=="T"){
            std::cout<<"accuracy of "<<(corrects/1000.0)<<" and average confidence of "<<(conifdence/1000.0)<<"\n";
        }
        else{
            std::cout<<(corrects/1000.0)<<" "<<(conifdence/1000.0)<<"\n";
        }
        return 0;

    } catch (const std::invalid_argument& e) {
        std::cerr << "Error: Inputs must be valid numbers.\n";
        return 1;
    } catch (const std::out_of_range& e) {
        std::cerr << "Error: Number is out of float range.\n";
        return 1;
    }
}
